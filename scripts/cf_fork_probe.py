#!/usr/bin/env python3
"""Run a CGC episode on an existing pair's demand and fork it (offline probe).

The pair directory supplies the controlled config and the byte-identical
demand.  Outputs go to a new probe directory; the pair is never modified.

``--mode replay-check`` forks at the given times with two unmodified
branches and compares every vehicle's state at the end of the horizon with
the main run, which validates that a fork reproduces the real continuation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.baselines.rule_episode_runner as runner_module  # noqa: E402
from src.baselines.rule_episode_runner import RuleEpisodeRunner  # noqa: E402
from src.control.conflict_gap_controller import (  # noqa: E402
    ConflictGapConfig,
    ConflictGapController,
)
from src.evaluation.counterfactual_fork import (  # noqa: E402
    Branch,
    CounterfactualForkHook,
    write_jsonl,
)

_original_command = runner_module._libsumo_command


def _command_with_rng_state(config: Any, output_dir: Path, state_precision: int = 15) -> list[str]:
    # Saved states must include the RNG so a branch reproduces the main run.
    return _original_command(config, output_dir) + [
        "--save-state.rng", "true", "--save-state.precision", str(state_precision)]


def probe_config(pair: Path, out: Path) -> Path:
    raw = yaml.safe_load((pair / "controlled_config.yaml").read_text(encoding="utf-8"))
    raw["paths"]["output_dir"] = str(out / "controlled")
    path = out / "probe_config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def run_probe(
    pair: Path,
    out: Path,
    gap_raw: dict[str, Any],
    *,
    planner: Any,
    horizon_s: float,
    track: Any = None,
    state_precision: int = 15,
) -> tuple[dict[str, Any], CounterfactualForkHook]:
    out.mkdir(parents=True, exist_ok=True)
    config_path = probe_config(pair, out)
    gap_config = ConflictGapConfig.from_mapping(gap_raw)
    hook = CounterfactualForkHook(
        state_dir=out / "state",
        horizon_s=horizon_s,
        planner=planner,
        on_result=write_jsonl(out / "forks.jsonl"),
        track=track,
    )

    def factory(**kwargs: Any) -> ConflictGapController:
        return ConflictGapController(
            project_root=ROOT, gap_config=gap_config, audit_dir=out / "runtime", **kwargs
        )

    if state_precision not in (15,17):raise ValueError('Unsupported state precision')
    runner_module._libsumo_command = lambda config,output: _command_with_rng_state(config,output,state_precision)
    try:
        summary = RuleEpisodeRunner(ROOT).run(
            config_path,
            controller_factory=factory,
            scenario_hook=hook,
            reuse_existing_route=True,
        )
    finally:
        runner_module._libsumo_command = _original_command
    return summary, hook


def snapshot(_controller: Any, libsumo: Any, _now: float) -> dict[str, Any]:
    return {
        vid: (
            libsumo.vehicle.getLaneID(vid),
            round(libsumo.vehicle.getLanePosition(vid), 3),
            round(libsumo.vehicle.getSpeed(vid), 3),
        )
        for vid in libsumo.vehicle.getIDList()
    }


def replay_check(args: argparse.Namespace, gap_raw: dict[str, Any]) -> int:
    times = {round(t, 1) for t in args.fork_times}

    def planner(_controller: Any, now: float, _libsumo: Any) -> list[Branch]:
        if round(now, 1) in times:
            return [Branch("replay_a"), Branch("replay_b")]
        return []

    main_states: dict[float, dict[str, Any]] = {}
    targets = {round(t + args.horizon, 1) for t in times}

    class Recorder(CounterfactualForkHook):
        def before_observe(self, *, libsumo: Any, simulation_time: float, states: Any, controller: Any) -> None:
            if round(simulation_time, 1) in targets:
                main_states[round(simulation_time, 1)] = snapshot(controller, libsumo, simulation_time)
            super().before_observe(
                libsumo=libsumo, simulation_time=simulation_time, states=states, controller=controller
            )

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config_path = probe_config(args.pair, out)
    gap_config = ConflictGapConfig.from_mapping(gap_raw)
    records: list[dict[str, Any]] = []
    hook = Recorder(
        state_dir=out / "state",
        horizon_s=args.horizon,
        planner=planner,
        on_result=records.append,
        track=snapshot,
    )

    def factory(**kwargs: Any) -> ConflictGapController:
        return ConflictGapController(
            project_root=ROOT, gap_config=gap_config, audit_dir=out / "runtime", **kwargs
        )

    runner_module._libsumo_command = _command_with_rng_state
    try:
        RuleEpisodeRunner(ROOT).run(
            config_path, controller_factory=factory, scenario_hook=hook, reuse_existing_route=True
        )
    finally:
        runner_module._libsumo_command = _original_command
    report = []
    complete = len(records) == len(times) and {round(r["fork_time"], 1) for r in records} == times
    for record in records:
        traces = [b["trace"] for b in record["branches"]]
        complete = complete and len(traces) == 2 and bool(traces[0]) and len(traces[0]) == len(traces[1])
        first_divergence = None
        for row_a, row_b in zip(*traces[:2]):
            if row_a != row_b:
                diff = sorted(k for k in set(row_a) | set(row_b) if row_a.get(k) != row_b.get(k))
                first_divergence = {"t": row_a["t"], "vehicles": [(k, row_a.get(k), row_b.get(k)) for k in diff[:4]]}
                break
        report.append({"fork_time": record["fork_time"], "a_vs_b_first_divergence": first_divergence})
        target = round(record["fork_time"] + args.horizon, 1)
        main = main_states.get(target, {})
        complete = complete and target in main_states
        for branch in record["branches"]:
            # The branch's last trace row is the state just before its final
            # step; the main snapshot is taken at the same simulation time.
            final = dict(branch["trace"][-1]) if branch["trace"] else {}
            final_t = final.pop("t", None)
            complete = complete and final_t == target
            mismatched = sorted(
                vid for vid in set(main) | set(final) if main.get(vid) != tuple(final.get(vid, ())) and main.get(vid) != final.get(vid)
            )
            report.append(
                {
                    "fork_time": record["fork_time"],
                    "branch": branch["name"],
                    "trace_start": branch["trace"][0].get("t") if branch["trace"] else None,
                    "compared_at": final_t,
                    "main_at": target,
                    "vehicles": len(main),
                    "main_snapshot_present": target in main_states,
                    "mismatched": len(mismatched),
                    "examples": [(v, main.get(v), final.get(v)) for v in mismatched[:3]],
                }
            )
    (out / "replay_check.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1, default=str))
    return 0 if complete and report and all(r.get("mismatched", 0) == 0 and not r.get("a_vs_b_first_divergence") for r in report) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gap-config", type=Path, default=Path("configs/conflict_gap/cgc_frozen_v3.yaml"))
    parser.add_argument("--mode", choices=["replay-check"], default="replay-check")
    parser.add_argument("--fork-times", type=float, nargs="+", default=[300.0])
    parser.add_argument("--horizon", type=float, default=20.0)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be new")
    gap_raw = yaml.safe_load(args.gap_config.read_text(encoding="utf-8")) or {}
    gap_raw.pop("plan_log", None)
    return replay_check(args, gap_raw)


if __name__ == "__main__":
    raise SystemExit(main())
