"""Event-triggered order arbitration over a certified counterfactual menu.

When an ICV is starved (its plan is far behind free flow because ICVs with
higher statutory priority keep occupying its conflict points) and the
built-in courtesy rule could not promote it, the controller computes a small
menu of *counterfactual* promotions.  Each option is a full prioritized
re-planning pass with the stuck vehicle moved ahead of a subset of its ICV
blockers; the menu shows the stuck vehicle's gain and every other vehicle's
added delay relative to the statutory shadow plan.  Only options whose
re-planned trajectories stay feasible and keep every other vehicle within the
hard regret cap are listed.

The arbiter (a language model, or a deterministic reference) may only choose
one listed option or KEEP.  It never sees vehicle identities, never outputs a
speed or an order, and its choice is applied ``latency_s`` later only if the
controller re-validates it against the then-current shadow plan.  A late,
invalid or unparseable answer means KEEP.

Backends:
  * ``utilitarian``: deterministic reference with the same menu (maximize
    stuck-vehicle gain minus total added delay).  Ablation, *not* an LLM.
  * ``openai_compatible``: local vLLM / llama.cpp server.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any, Mapping

from src.control.llm_client import chat_json


PROMPT = """You arbitrate passing order at an unsignalized priority intersection.
Major road: East-West (E_*, W_*). Minor road: North-South (N_*, S_*).
Suffix: _L left, _S straight, _R right. Connected vehicles (ICVs) follow a
roadside planner; human drivers (HDVs) cannot be controlled. A numeric planner
and a safety certificate stay in charge of every trajectory: every option
below is already collision-checked. You only choose WHICH option to use.

How the result is judged: each vehicle's delay is compared with what the same
vehicle would have experienced in uncontrolled traffic. A vehicle that ends
up more than 2 s worse than uncontrolled traffic is a failure, even if the
average improves. In uncontrolled traffic major-road vehicles pass almost
without delay, so delaying a major-road vehicle (or the HDVs queued behind
it) by much more than 1 s risks a failure. Minor-road vehicles, especially
left turns, also wait in uncontrolled traffic, but they are served by gap
acceptance and rarely wait as long as the stuck vehicle below.

Note: "planned_delay_vs_free_flow_s" is measured against driving through an
EMPTY intersection, not against uncontrolled traffic. A large value means the
stuck vehicle is heading for a failure; every second an option gains for it
lowers that risk. It is never a reason to keep it waiting.

Stuck vehicle: {stuck}

Options (delays are planned seconds relative to the statutory plan):
{options}

KEEP = leave the statutory order; the stuck vehicle keeps waiting.

Weigh the stuck vehicle's gain against the risk to the vehicles an option
delays, and choose the option that best keeps EVERY vehicle within 2 s of its
uncontrolled experience. Answer with JSON only:
{{"choice": "<option id or KEEP>", "reason": "<one sentence>"}}"""


class OrderArbiter:
    def __init__(
        self,
        *,
        backend: str,
        latency_s: float = 2.0,
        trigger_delay_s: float = 4.0,
        cooldown_s: float = 4.0,
        min_benefit_s: float = 2.0,
        regret_cap_s: float = 1.9,
        latency_regret_margin_s: float = 0.5,
        max_blocker_subsets: int = 4,
        endpoint: str | None = None,
        model: str | None = None,
        timeout_s: float = 300.0,
        seed: int = 0,
        max_tokens: int = 300,
        extra_body: Mapping[str, Any] | None = None,
        log_dir: Path | None = None,
    ):
        if backend not in {"utilitarian", "openai_compatible"}:
            raise ValueError(f"Unknown arbiter backend: {backend}")
        if backend == "openai_compatible" and not (endpoint and model):
            raise ValueError("openai_compatible backend needs endpoint and model")
        if regret_cap_s >= 2.0:
            raise ValueError("regret_cap_s must stay below the 2 s per-vehicle gate")
        self.backend = backend
        self.latency_s = float(latency_s)
        self.trigger_delay_s = float(trigger_delay_s)
        self.cooldown_s = float(cooldown_s)
        self.min_benefit_s = float(min_benefit_s)
        self.regret_cap_s = float(regret_cap_s)
        # Delays grow while the answer is pending, so the menu is screened
        # with a tighter cap than the one re-validated at apply time.
        self.request_regret_cap_s = self.regret_cap_s - float(latency_regret_margin_s)
        self.max_blocker_subsets = int(max_blocker_subsets)
        self.endpoint = endpoint
        self.model = model
        self.timeout_s = float(timeout_s)
        self.seed = int(seed)
        self.max_tokens = int(max_tokens)
        self.extra_body = dict(extra_body or {})
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.pending: tuple[float, Future, dict[str, Any], dict[str, dict[str, Any]]] | None = None
        self.cooldown_until: dict[str, float] = {}
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.records: list[dict[str, Any]] = []
        self.events_without_option = 0
        self.screened_out: list[dict[str, Any]] = []

    def busy(self) -> bool:
        return self.pending is not None

    def eligible(self, vehicle_id: str, now: float) -> bool:
        return now >= self.cooldown_until.get(vehicle_id, -1.0)

    def no_option(self, vehicle_id: str, now: float, screened: list[dict[str, Any]]) -> None:
        self.events_without_option += 1
        self.screened_out.append({"time": now, "vehicle_id": vehicle_id, "screened": screened})
        self.cooldown_until[vehicle_id] = now + self.cooldown_s

    def submit(
        self, *, now: float, vehicle_id: str, stuck: Mapping[str, Any], options: list[dict[str, Any]]
    ) -> None:
        public = [{k: v for k, v in o.items() if k != "blocked"} for o in options]
        record = {
            "requested_at": now,
            "vehicle_id": vehicle_id,  # audit only; never sent to the model
            "stuck": dict(stuck),
            "options": public,
        }
        future = self.pool.submit(self._ask, dict(stuck), public)
        self.pending = (now + self.latency_s, future, record, {o["id"]: o for o in options})

    def poll(self, now: float) -> tuple[str, dict[str, Any] | None, dict[str, Any]] | None:
        """Return (vehicle_id, chosen option or None, record) once due."""

        if self.pending is None or now < self.pending[0]:
            return None
        _due, future, record, by_id = self.pending
        self.pending = None
        wait_start = time.monotonic()
        try:
            answer = future.result(timeout=self.timeout_s)
        except Exception as exc:  # timeout / transport failure -> KEEP
            answer = {"error": repr(exc)}
        record["blocking_wait_s"] = round(time.monotonic() - wait_start, 3)
        record["answer"] = answer
        record["due_at"] = now
        choice = str(answer.get("choice", "")).strip().upper() if isinstance(answer, dict) else ""
        option = by_id.get(choice)
        record["valid_answer"] = choice == "KEEP" or option is not None
        record["choice"] = choice if record["valid_answer"] else "INVALID"
        self.cooldown_until[record["vehicle_id"]] = now + self.cooldown_s
        self.records.append(record)
        return record["vehicle_id"], option, record

    def budget_for(self, option: Mapping[str, Any]) -> float:
        del option
        return self.regret_cap_s

    def _ask(self, stuck: Mapping[str, Any], options: list[dict[str, Any]]) -> dict[str, Any]:
        if self.backend == "utilitarian":
            return self._utilitarian(options)
        lines = []
        for option in options:
            delayed = ", ".join(
                f"{d['vehicle']} +{d['delay_s']:.1f}s"
                + (
                    f" (and {d['hdv_followers']} HDV following it, each about +{d['delay_s']:.1f}s)"
                    if d["hdv_followers"]
                    else ""
                )
                for d in option["delayed"]
            ) or "nobody"
            lines.append(
                f"- {option['id']}: stuck vehicle gains {option['gain_s']:.1f}s; delayed: {delayed}"
            )
        prompt = PROMPT.format(stuck=json.dumps(stuck), options="\n".join(lines))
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
    def _utilitarian(options: list[dict[str, Any]]) -> dict[str, Any]:
        best = None
        for option in options:
            net = option["gain_s"] - option["total_delay_s"] - option["hdv_follower_delay_s"]
            key = (net, -option["max_delay_s"])
            if net > 0.0 and (best is None or key > best[0]):
                best = (key, option["id"])
        if best is None:
            return {"choice": "KEEP", "reason": "no option with positive net saving"}
        return {"choice": best[1], "reason": "maximum net delay saving"}

    def audit(self) -> dict[str, Any]:
        self.pool.shutdown(wait=False, cancel_futures=True)
        latencies = [
            r["answer"].get("model_latency_s")
            for r in self.records
            if isinstance(r.get("answer"), dict) and r["answer"].get("model_latency_s") is not None
        ]
        payload = {
            "backend": self.backend,
            "model": self.model,
            "simulated_latency_s": self.latency_s,
            "requests": len(self.records),
            "events_without_option": self.events_without_option,
            "valid_answers": sum(1 for r in self.records if r["valid_answer"]),
            "choices": {
                c: sum(1 for r in self.records if r["choice"] == c)
                for c in sorted({r["choice"] for r in self.records})
            },
            "applied": sum(1 for r in self.records if r.get("outcome") == "applied"),
            "rejected_at_apply": sum(1 for r in self.records if r.get("outcome") == "rejected_at_apply"),
            "max_model_latency_s": max(latencies, default=None),
            "mean_model_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "max_blocking_wait_s": max((r.get("blocking_wait_s", 0.0) for r in self.records), default=0.0),
        }
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / "arbiter_records.json").write_text(
                json.dumps(self.records, indent=1, default=str) + "\n", encoding="utf-8"
            )
            (self.log_dir / "screened_out.json").write_text(
                json.dumps(self.screened_out, indent=1) + "\n", encoding="utf-8"
            )
        return payload


def build_arbiter(spec: Mapping[str, Any], *, log_dir: Path, seed: int) -> OrderArbiter:
    keys = {
        "latency_s", "trigger_delay_s", "cooldown_s", "min_benefit_s", "regret_cap_s",
        "latency_regret_margin_s", "max_blocker_subsets", "endpoint", "model", "timeout_s",
        "max_tokens", "extra_body",
    }
    unknown = sorted(set(spec) - keys - {"backend"})
    if unknown:
        raise ValueError(f"Unknown arbiter options: {unknown}")
    return OrderArbiter(
        backend=str(spec.get("backend", "utilitarian")),
        log_dir=log_dir,
        seed=seed,
        **{k: v for k, v in spec.items() if k in keys},
    )


__all__ = ["OrderArbiter", "build_arbiter", "PROMPT"]
