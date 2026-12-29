#!/usr/bin/env python3
"""Audit finite-horizon action effects; never report these as final returns."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(root: Path, validation_seeds: set[int]) -> dict:
    trials = []
    episodes = []
    for done_path in sorted(root.rglob("done.json")):
        done = json.loads(done_path.read_text())
        if done.get("backend") != "isolated_restart_v1":
            raise ValueError(f"Unvalidated backend: {done_path}")
        validation = done.get("validation", {})
        if not all(validation.get(k) for k in (
            "teacher_replays_equal", "main_tripinfo_equal", "complete_vehicle_outcomes"
        )):
            raise ValueError(f"Missing integrity validation: {done_path}")
        pair = Path(done["pair"])
        seed = int(pair.name.removeprefix("seed_"))
        flow = int(pair.parents[1].name.removeprefix("f"))
        split = "validation" if seed in validation_seeds else "training"
        episodes.append(dict(flow=flow, seed=seed, split=split,
                             forks=done["forks"], main_vehicles=validation["main_vehicle_count"]))
        for line in (done_path.parent / "forks.jsonl").read_text().splitlines():
            record = json.loads(line)
            teacher = next(b for b in record["branches"] if b["name"] == "teacher")
            baseline = teacher["final_outcomes"]
            for branch in record["branches"]:
                if branch["option"] == "teacher":
                    continue
                outcomes = branch["final_outcomes"]
                same_cohort = set(outcomes) == set(baseline)
                row = dict(flow=flow, seed=seed, split=split, fork_time=record["fork_time"],
                           candidate=branch["cand"], option=branch["option"],
                           same_vehicle_cohort=same_cohort,
                           teacher_only=sorted(set(baseline) - set(outcomes)),
                           option_only=sorted(set(outcomes) - set(baseline)),
                           unfinished_teacher=sum(x["unfinished"] for x in baseline.values()),
                           unfinished_option=sum(x["unfinished"] for x in outcomes.values()),
                           collision_ids=branch["collisions"],
                           new_collision_ids=sorted(set(branch["collisions"]) - set(teacher["collisions"])))
                if same_cohort:
                    delta = {v: outcomes[v]["time_loss"] - baseline[v]["time_loss"] for v in baseline}
                    waiting = sum(outcomes[v]["waiting_time"] - baseline[v]["waiting_time"] for v in baseline)
                    row.update(time_loss_delta_sum=sum(delta.values()), waiting_delta_sum=waiting,
                               worst_time_loss_delta=max(delta.values(), default=0.0),
                               changed_vehicles=sum(abs(d) > 1e-6 for d in delta.values()))
                else:
                    row.update(time_loss_delta_sum=None, waiting_delta_sum=None,
                               worst_time_loss_delta=None, changed_vehicles=None)
                trials.append(row)
    counts = Counter()
    for trial in trials:
        d = trial["time_loss_delta_sum"]
        outcome = "unscored_cohort_mismatch" if d is None else (
            "lower_window_time_loss" if d < -1e-6 else
            "higher_window_time_loss" if d > 1e-6 else "unchanged_window_time_loss")
        counts[f"{trial['split']}/{trial['option']}/{outcome}"] += 1
    return dict(schema="wmrl_finite_horizon_audit_v1", scope="finite_horizon_not_final_return",
                formal_acceptance_evaluated=False,
                action_observation_aligned=bool(episodes) and all(
                    json.loads(p.read_text()).get("validation", {}).get("action_observation_aligned", False)
                    for p in root.rglob("done.json")),
                episodes=episodes, action_trials=len(trials), counts=dict(sorted(counts.items())), trials=trials)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--validation-seeds", type=int, nargs="+", default=list(range(1061, 1073)))
    args = ap.parse_args()
    report = summarize(args.root, set(args.validation_seeds))
    if not report["episodes"]:
        ap.error("No completed, integrity-validated episodes found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    main()
