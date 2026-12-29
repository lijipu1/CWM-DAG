"""Slow-loop regime supervisor for the conflict-gap controller.

The language model never issues speeds, orders or safety decisions.  Every
``period_s`` of simulated time it receives an aggregated, anonymised traffic
summary and may select one *pre-certified* parameter profile.  All profiles
keep separations at or above the certified floor; an invalid, late or
unparseable answer keeps the current profile.

Latency is simulated explicitly: a request issued at simulation time t takes
effect at t + ``latency_s`` (the simulator waits for the answer if needed, and
the wait is recorded).  This keeps closed-loop results honest about the fact
that a large model cannot act inside the 0.2 s control cycle.

Backends:
  * ``rule``: deterministic reference policy using the same summary.  It is a
    plumbing/ablation baseline, *not* an LLM result.
  * ``openai_compatible``: any OpenAI-compatible chat endpoint (for example a
    local llama.cpp/Qwen server), configured by URL and model name.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any, Mapping

from src.control.conflict_gap_controller import ConflictGapConfig
from src.control.llm_client import chat_json


# Every profile is a bounded deviation from the frozen configuration. None of
# them lowers a PET below the certified values used in validation.
CERTIFIED_PROFILES: dict[str, dict[str, Any]] = {
    "cooperative": {},
    "cautious_hdv": {
        "pet_hdv_s": 2.6,
        "hdv_uncertainty_growth": 0.12,
        "certificate_extra_margin_s": 0.2,
    },
    "throughput": {
        "courtesy_max_delay_s": 1.5,
        "courtesy_trigger_delay_s": 2.0,
        "courtesy_min_benefit_s": 2.0,
    },
}

PROMPT = """You supervise a roadside controller at an unsignalized priority
intersection (major road E-W, minor road N-S). Connected vehicles (ICVs) are
coordinated; human-driven vehicles (HDVs) are not controllable. You may only
choose one parameter profile; the numeric planner and safety certificate stay
in charge of every vehicle.

Profiles:
- cooperative: default.
- cautious_hdv: larger HDV separation; use when HDVs behave erratically
  (hard braking, many aborted certificates) even if efficiency drops.
- throughput: more ICV-ICV courtesy; use when ICVs dominate and minor-road
  ICVs accumulate delay while major-road ICVs flow freely.

Traffic summary for the last {window:.0f} s:
{summary}

Answer with JSON only: {{"profile": "<name>", "reason": "<one sentence>"}}"""


class RegimeSupervisor:
    def __init__(
        self,
        *,
        base_config: ConflictGapConfig,
        backend: str,
        period_s: float = 30.0,
        latency_s: float = 10.0,
        log_dir: Path | None = None,
        endpoint: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
        seed: int = 0,
        max_tokens: int = 200,
        extra_body: Mapping[str, Any] | None = None,
        min_dwell_s: float = 0.0,
    ):
        if backend not in {"rule", "openai_compatible"}:
            raise ValueError(f"Unknown supervisor backend: {backend}")
        if backend == "openai_compatible" and not (endpoint and model):
            raise ValueError("openai_compatible backend needs endpoint and model")
        self.base_config = base_config
        self.backend = backend
        self.period_s = float(period_s)
        self.latency_s = float(latency_s)
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.endpoint = endpoint
        self.model = model
        self.timeout_s = float(timeout_s)
        self.seed = int(seed)
        self.max_tokens = int(max_tokens)
        self.extra_body = dict(extra_body or {})
        self.current = "cooperative"
        # A profile change re-plans every vehicle; frequent switching was
        # shown to disrupt executing plans, so a profile is held this long.
        self.min_dwell_s = float(min_dwell_s)
        self.current_since = 0.0
        self.next_request_time = self.period_s
        self.pending: tuple[float, Future, dict[str, Any]] | None = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.records: list[dict[str, Any]] = []
        self.window_start_counts: dict[str, float] = {}

    # Called by the controller every roadside decision.
    def maybe_update(self, *, simulation_time: float, controller: Any) -> ConflictGapConfig | None:
        update = None
        if self.pending is not None and simulation_time >= self.pending[0]:
            due, future, record = self.pending
            wait_start = time.monotonic()
            try:
                answer = future.result(timeout=self.timeout_s)
            except Exception as exc:  # timeout or transport failure keeps profile
                answer = {"error": repr(exc)}
            record["blocking_wait_s"] = round(time.monotonic() - wait_start, 3)
            record["applied_at"] = simulation_time
            profile = answer.get("profile") if isinstance(answer, dict) else None
            record["answer"] = answer
            if profile in CERTIFIED_PROFILES:
                record["accepted"] = True
                if profile != self.current:
                    if simulation_time - self.current_since < self.min_dwell_s:
                        record["held_by_dwell"] = True
                    else:
                        self.current = profile
                        self.current_since = simulation_time
                        update = self.config_for(profile)
            else:
                record["accepted"] = False
            self.records.append(record)
            self.pending = None
        if self.pending is None and simulation_time >= self.next_request_time:
            summary = self.summarize(controller, simulation_time)
            record = {
                "requested_at": simulation_time,
                "current_profile": self.current,
                "summary": summary,
            }
            future = self.pool.submit(self._ask, summary)
            self.pending = (simulation_time + self.latency_s, future, record)
            self.next_request_time = simulation_time + self.period_s
        return update

    def config_for(self, profile: str) -> ConflictGapConfig:
        return replace(self.base_config, **CERTIFIED_PROFILES[profile])

    def summarize(self, controller: Any, now: float) -> dict[str, Any]:
        audit = controller.gap_audit
        counts = {
            "planned_icv_steps": audit.planned_icv_steps,
            "delayed_plan_steps": audit.delayed_plan_steps,
            "stop_plan_steps": audit.stop_plan_steps,
            "committed_without_certificate_steps": audit.committed_without_certificate_steps,
            "courtesy_insertions": audit.courtesy_insertions,
            "certified_entries": audit.certified_entries,
            "native_entries": audit.native_entries,
        }
        delta = {k: v - self.window_start_counts.get(k, 0) for k, v in counts.items()}
        self.window_start_counts = counts
        states = list(controller.state_by_vehicle.values())
        icv = [s for s in states if s.vehicle_type == "ICV"]
        hdv = [s for s in states if s.vehicle_type != "ICV"]
        minor_delay = [
            r.get("planned_entry_time", 0.0) - r.get("free_flow_entry_time", 0.0)
            for r in controller._current_control_rows
            if str(r.get("movement_id", ""))[:1] in {"N", "S"}
        ]
        major_delay = [
            r.get("planned_entry_time", 0.0) - r.get("free_flow_entry_time", 0.0)
            for r in controller._current_control_rows
            if str(r.get("movement_id", ""))[:1] in {"E", "W"}
        ]
        hard_braking = sum(1 for s in hdv if s.acceleration < -4.0)
        return {
            "time_s": round(now, 1),
            "vehicles_in_network": {"icv": len(icv), "hdv": len(hdv)},
            "icv_share": round(len(icv) / max(1, len(states)), 2),
            "stopped_near_line": sum(
                1 for s in states
                if s.speed < 0.1 and (s.distance_to_stop_line or 999.0) < 30.0
            ),
            "hdv_hard_braking_now": hard_braking,
            "minor_icv_mean_plan_delay_s": round(sum(minor_delay) / len(minor_delay), 2) if minor_delay else 0.0,
            "major_icv_mean_plan_delay_s": round(sum(major_delay) / len(major_delay), 2) if major_delay else 0.0,
            "controller_counts_last_window": delta,
        }

    def _ask(self, summary: Mapping[str, Any]) -> dict[str, Any]:
        if self.backend == "rule":
            return self._rule(summary)
        prompt = PROMPT.format(window=self.period_s, summary=json.dumps(summary, indent=1))
        return chat_json(
            endpoint=str(self.endpoint),
            model=str(self.model),
            prompt=prompt,
            timeout_s=self.timeout_s,
            seed=self.seed,
            max_tokens=self.max_tokens,
            extra_body=self.extra_body,
        )

    @staticmethod
    def _rule(summary: Mapping[str, Any]) -> dict[str, Any]:
        counts = summary["controller_counts_last_window"]
        if summary["hdv_hard_braking_now"] > 0 or counts["committed_without_certificate_steps"] > 5:
            return {"profile": "cautious_hdv", "reason": "HDV hard braking or lost certificates"}
        if summary["icv_share"] >= 0.7 and summary["minor_icv_mean_plan_delay_s"] > 3.0:
            return {"profile": "throughput", "reason": "ICV-dominant with delayed minor-road ICVs"}
        return {"profile": "cooperative", "reason": "nominal"}

    def audit(self) -> dict[str, Any]:
        self.pool.shutdown(wait=False, cancel_futures=True)
        accepted = [r for r in self.records if r.get("accepted")]
        payload = {
            "backend": self.backend,
            "model": self.model,
            "period_s": self.period_s,
            "simulated_latency_s": self.latency_s,
            "requests": len(self.records),
            "accepted": len(accepted),
            "profile_switches": sum(
                1
                for r in accepted
                if r["answer"].get("profile") != r["current_profile"] and not r.get("held_by_dwell")
            ),
            "held_by_dwell": sum(1 for r in self.records if r.get("held_by_dwell")),
            "min_dwell_s": self.min_dwell_s,
            "max_blocking_wait_s": max((r.get("blocking_wait_s", 0.0) for r in self.records), default=0.0),
        }
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / "supervisor_records.json").write_text(
                json.dumps(self.records, indent=1, default=str) + "\n", encoding="utf-8"
            )
        return payload


def build_supervisor(
    spec: Mapping[str, Any], *, base_config: ConflictGapConfig, log_dir: Path, seed: int
) -> RegimeSupervisor:
    return RegimeSupervisor(
        base_config=base_config,
        backend=str(spec.get("backend", "rule")),
        period_s=float(spec.get("period_s", 30.0)),
        latency_s=float(spec.get("latency_s", 10.0)),
        log_dir=log_dir,
        endpoint=spec.get("endpoint"),
        model=spec.get("model"),
        timeout_s=float(spec.get("timeout_s", 120.0)),
        seed=seed,
        max_tokens=int(spec.get("max_tokens", 200)),
        extra_body=spec.get("extra_body"),
        min_dwell_s=float(spec.get("min_dwell_s", 0.0)),
    )


__all__ = ["CERTIFIED_PROFILES", "RegimeSupervisor", "build_supervisor"]
