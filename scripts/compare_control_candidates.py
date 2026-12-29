"""Compare completed candidate scenes to the same-machine baseline.

Raw paired thresholds stay unchanged. A changed native arm makes a scene
incomparable. This tool never promotes a candidate or exempts safety labels.
"""
import argparse
import csv
import json
from pathlib import Path


def read_scene(directory):
    with (directory / "paired_vehicle_deltas.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {r["vehicle_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate paired IDs in {directory}")
    return by_id


def is_tail(row):
    return row["vehicle_type"] == "ICV" and (
        float(row["waiting_time_delta"]) > 2.0 + 1e-9
        or float(row["time_loss_delta"]) > 6.5 + 1e-9
    )


def metrics(rows, vehicle_type):
    cohort = [r for r in rows.values() if r["vehicle_type"] == vehicle_type]
    if not cohort:
        return {"count": 0}
    return {
        "count": len(cohort),
        "mean_wait_improvement": -sum(float(r["waiting_time_delta"]) for r in cohort) / len(cohort),
        "mean_loss_improvement": -sum(float(r["time_loss_delta"]) for r in cohort) / len(cohort),
        "max_wait_regression": max(float(r["waiting_time_delta"]) for r in cohort),
        "max_loss_regression": max(float(r["time_loss_delta"]) for r in cohort),
        "raw_icv_tail_count": sum(is_tail(r) for r in cohort),
    }


def compare(baseline, candidate):
    report = json.loads((candidate / "paired_matrix_report.json").read_text(encoding="utf-8"))
    base_report = json.loads((baseline / "paired_matrix_report.json").read_text(encoding="utf-8"))
    scenes = []
    for path in sorted(candidate.glob("penetration_*/seed_*/paired_vehicle_deltas.csv")):
        relative = path.parent.relative_to(candidate)
        before = read_scene(baseline / relative)
        after = read_scene(path.parent)
        if set(before) != set(after):
            raise ValueError(f"Cohort changed: {relative}")
        native_changes = []
        for vid in before:
            a, b = before[vid], after[vid]
            for field in ("vehicle_type", "movement_id", "native_waiting_time", "native_time_loss", "native_duration"):
                if a[field] != b[field]:
                    native_changes.append({"vehicle_id": vid, "field": field,
                                           "baseline": a[field], "candidate": b[field]})
        old_tails = {vid for vid, r in before.items() if is_tail(r)}
        new_tails = {vid for vid, r in after.items() if is_tail(r)}
        old_comparison = json.loads((baseline / relative / "paired_comparison.json").read_text(encoding="utf-8"))
        new_comparison = json.loads((path.parent / "paired_comparison.json").read_text(encoding="utf-8"))
        scenes.append({
            "scene": relative.as_posix(), "same_native_arm": not native_changes,
            "native_changes": native_changes,
            "baseline_icv": metrics(before, "ICV"), "candidate_icv": metrics(after, "ICV"),
            "baseline_hdv": metrics(before, "HDV"), "candidate_hdv": metrics(after, "HDV"),
            "resolved_tail_ids": sorted(old_tails - new_tails),
            "new_tail_ids": sorted(new_tails - old_tails),
            "baseline_safety_delta": old_comparison["safety_delta"],
            "candidate_safety_delta": new_comparison["safety_delta"],
            "baseline_supervision_gates": old_comparison["supervision_gates"],
            "candidate_supervision_gates": new_comparison["supervision_gates"],
        })
    return {
        "baseline": str(baseline.resolve()), "candidate": str(candidate.resolve()),
        "baseline_matrix_complete": base_report["pair_count_complete"],
        "candidate_requested_matrix_complete": report["pair_count_complete"],
        "candidate_pair_count": report["pair_count"],
        "candidate_expected_pair_count": report["expected_pair_count"],
        "all_native_arms_identical": bool(scenes) and all(s["same_native_arm"] for s in scenes),
        "reported_formal_acceptance": report["aggregate"]["formal_acceptance_passed"],
        "promotion": False,
        "note": "Development comparison only. Full six-penetration matrix and fresh seeds are required for promotion.",
        "scenes": scenes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for scene in result["scenes"]:
        print(scene["scene"], "native_identical=", scene["same_native_arm"],
              "before=", scene["baseline_icv"], "after=", scene["candidate_icv"])


if __name__ == "__main__":
    main()
