"""Check causal branch identity and no-op replay before comparing outcomes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def snapshot_comparison(left, right):
    errors, audit_order_differences = [], []
    for key in ("simulation_time", "root_id", "affected_ids", "sumo_state_sha256", "proposal"):
        if left[key] != right[key]:
            errors.append(key)
    if not left["sumo_rng_tags"] or left["sumo_rng_tags"] != right["sumo_rng_tags"]:
        errors.append("missing_or_different_sumo_rng")
    if set(left["controller_state"]) != set(right["controller_state"]):
        errors.append("controller_component_set")
    for key in left["controller_state"]:
        a, b = left["controller_state"][key], right["controller_state"].get(key)
        if a == b:
            continue
        # This field is only appended to and emitted by collect_metrics();
        # its ordering is not read by scheduling or execution. Preserve the
        # raw mismatch in the report; require identical records/counts.
        if (key == "v39_bounded_work_conserving_rejection_samples" and isinstance(b, list)
                and Counter(json.dumps(x, sort_keys=True) for x in a)
                == Counter(json.dumps(x, sort_keys=True) for x in b)):
            audit_order_differences.append(key)
        else:
            errors.append("controller:" + key)
    return {"decision_state_equal": not errors, "errors": errors,
            "raw_controller_digest_equal": left["controller_sha256"] == right["controller_sha256"],
            "audit_only_order_differences": audit_order_differences}


def prefix_hash(path, before):
    digest = hashlib.sha256()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if float(row["simulation_time"]) < before - 1e-9:
                digest.update(json.dumps(row, sort_keys=True).encode())
                digest.update(b"\n")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("repair", type=Path)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshots = {name: json.loads(getattr(args, name).joinpath("branch_snapshot.json").read_text(encoding="utf-8"))
                 for name in ("baseline", "repeat", "repair")}
    identity = {name: snapshot_comparison(snapshots["baseline"], snapshots[name])
                for name in ("repeat", "repair")}
    from compare_control_candidates import compare
    from audit_cooperative_flow import flow_metrics
    comparison = compare(args.baseline, args.repair)
    noop = compare(args.baseline, args.repeat)
    scene = comparison["scenes"][0]["scene"]
    errors = []
    if not all(x["decision_state_equal"] for x in identity.values()):
        errors.append("decision_state_mismatch")
    for name in ("baseline", "repeat", "repair"):
        report = json.loads((getattr(args, name)/"paired_matrix_report.json").read_text())
        if not report["pair_count_complete"] or report["pair_count"] != 1:
            errors.append(name + ":incomplete_pair")
    equal_files = {}
    for filename in ("paired_vehicle_deltas.csv", "controlled/vehicle_trajectory.csv", "native_baseline/vehicle_trajectory.csv"):
        baseline = (args.baseline/scene/filename).read_bytes()
        equal_files[filename] = {
            "repeat": baseline == (args.repeat/scene/filename).read_bytes(),
            "historical": baseline == (args.historical/scene/filename).read_bytes()}
        if not all(equal_files[filename].values()):
            errors.append("noop_or_historical_mismatch:" + filename)
    prefixes = {name: prefix_hash(getattr(args, name)/scene/"controlled/vehicle_trajectory.csv",
                                 snapshots["baseline"]["simulation_time"])
                for name in ("baseline", "repeat", "repair")}
    if len(set(prefixes.values())) != 1:
        errors.append("trajectory_prefix_mismatch")
    if not comparison["all_native_arms_identical"]:
        errors.append("native_arm_changed")
    flows = {name: flow_metrics(getattr(args, name)/scene) for name in ("baseline", "repair")}
    result = {"causal_comparison_valid": not errors, "errors": errors,
              "branch_time": snapshots["baseline"]["simulation_time"],
              "affected_ids": snapshots["baseline"]["affected_ids"],
              "state_identity": identity, "noop_and_historical_files": equal_files,
              "trajectory_prefix_hashes": prefixes, "comparison": comparison, "flows": flows,
              "method": "Deterministic full replay; one generic repair intervention; no save/load restoration; SSM remains enabled.",
              "scope": "One complete scene and one intervention. Not generalization or promotion.", "promotion": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"causal_comparison_valid": not errors, "errors": errors,
                      "branch_time": result["branch_time"]}))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
