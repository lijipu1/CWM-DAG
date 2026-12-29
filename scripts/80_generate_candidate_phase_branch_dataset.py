from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.counterfactual_branch_runner import run_counterfactual_branches


def main() -> None:
    output = ROOT / "outputs/hierarchical_dreamer/candidate_phase_counterfactual_v1"
    output.mkdir(parents=True, exist_ok=True)
    manifests = []
    phase_counts: Counter[str] = Counter()
    aggregate = output / "counterfactual_branches.jsonl"
    with aggregate.open("w", encoding="utf-8") as target:
        for level in ("low", "medium", "high"):
            for penetration in (30, 50, 80):
                for seed in (7, 13, 21, 42):
                    scenario = f"rule_formal_{level}_{penetration}_seed{seed}"
                    run_dir = output / "scenarios" / scenario
                    manifest = run_counterfactual_branches(
                        project_root=ROOT,
                        config_path=ROOT / "configs/experiments" / f"{scenario}.yaml",
                        output_dir=run_dir,
                        horizon_steps=25,
                        maximum_branch_points=4,
                        minimum_branch_spacing_seconds=10.0,
                    )
                    manifests.append(manifest)
                    with (run_dir / "counterfactual_branches.jsonl").open(encoding="utf-8") as source:
                        for line in source:
                            row = json.loads(line)
                            phase_counts[row["candidate_phase_id"]] += 1
                            target.write(json.dumps(row, sort_keys=True) + "\n")
    checks = {
        "all_36_scenarios_present": len(manifests) == 36,
        "all_scenarios_have_branches": all(item["branch_point_count"] > 0 for item in manifests),
        "train_seeds_present": {7, 13, 21}.issubset({item["seed"] for item in manifests}),
        "validation_seed42_present": any(item["seed"] == 42 for item in manifests),
        "seed100_absent": all(item["seed"] != 100 for item in manifests),
        "multiple_phase_ids_present": len(phase_counts) >= 12,
    }
    manifest = {
        "schema_version": "sumo_candidate_phase_branch_dataset_v1",
        "scenario_count": len(manifests),
        "sample_count": sum(item["sample_count"] for item in manifests),
        "train_seeds": [7, 13, 21], "validation_seed": 42,
        "seed100_access_count": 0, "phase_counts": dict(sorted(phase_counts.items())),
        "checks": checks,
        "approved_for_candidate_phase_risk_training": all(checks.values()),
        "scenario_manifests": manifests,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "scenario_manifests"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
