#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.reservation_counterfactual_branch_runner import (  # noqa: E402
    run_reservation_counterfactual_branches,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate audited SUMO reservation-plan counterfactual branches."
    )
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon-steps", type=int, default=25)
    parser.add_argument("--maximum-branch-points", type=int, default=20)
    parser.add_argument("--minimum-spacing-seconds", type=float, default=4.0)
    parser.add_argument("--scenario-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--penetrations",
        type=int,
        nargs="+",
        choices=(10, 30, 50, 80),
        help="Only generate the selected fixed ICV penetration cells.",
    )
    args = parser.parse_args()
    corpus = args.corpus_root.resolve()
    output = args.output_dir.resolve()
    scenario_configs = sorted(corpus.glob("*/*/scenario_config.yaml"))
    if args.penetrations:
        suffixes = tuple(
            f"_{penetration}_seed" for penetration in args.penetrations
        )
        scenario_configs = [
            path for path in scenario_configs if any(value in path.parent.name for value in suffixes)
        ]
    if args.scenario_limit is not None:
        scenario_configs = scenario_configs[: args.scenario_limit]
    if not scenario_configs:
        raise FileNotFoundError("No reservation corpus scenarios were found.")
    manifests: list[dict] = []
    candidate_counts: Counter[str] = Counter()
    aggregate = output / "reservation_counterfactual_branches.jsonl"
    output.mkdir(parents=True, exist_ok=True)
    with aggregate.open("w", encoding="utf-8") as target:
        for index, config_path in enumerate(scenario_configs, 1):
            ordering = config_path.parent.parent.name
            scenario = config_path.parent.name
            source_scenario_id = f"{ordering}/{scenario}"
            run_dir = output / "scenarios" / ordering / scenario
            if args.resume and (run_dir / "manifest.json").is_file():
                manifest = json.loads(
                    (run_dir / "manifest.json").read_text(encoding="utf-8")
                )
            else:
                manifest = run_reservation_counterfactual_branches(
                    project_root=ROOT,
                    config_path=config_path,
                    output_dir=run_dir,
                    source_scenario_id=source_scenario_id,
                    horizon_steps=args.horizon_steps,
                    maximum_branch_points=args.maximum_branch_points,
                    minimum_branch_spacing_seconds=args.minimum_spacing_seconds,
                )
            manifests.append(manifest)
            with (
                run_dir / "reservation_counterfactual_branches.jsonl"
            ).open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    candidate_counts[row["candidate_id"]] += 1
                    target.write(json.dumps(row, sort_keys=True) + "\n")
            print(
                f"reservation branch {index}/{len(scenario_configs)} "
                f"{source_scenario_id}: points={manifest['branch_point_count']} "
                f"samples={manifest['sample_count']}",
                flush=True,
            )
    seeds = {int(item["seed"]) for item in manifests}
    checks = {
        "all_requested_scenarios_present": len(manifests) == len(scenario_configs),
        "all_nonempty_scenarios_have_two_way_counterfactuals": all(
            item["sample_count"] >= 2 * item["branch_point_count"]
            for item in manifests
            if item["branch_point_count"] > 0
        ),
        "train_seeds_present": {7, 13, 21}.issubset(seeds),
        "validation_seed42_present": 42 in seeds,
        "seed100_absent": 100 not in seeds,
        "multiple_candidate_ids_present": len(candidate_counts) >= 2,
        "state_restore_within_tolerance": all(
            max(item["maximum_state_restore_error_by_field"].values()) <= 0.05
            for item in manifests
        ),
    }
    manifest = {
        "schema_version": "sumo_reservation_counterfactual_branch_dataset_v1",
        "scenario_count": len(manifests),
        "nonempty_scenario_count": sum(
            item["branch_point_count"] > 0 for item in manifests
        ),
        "branch_point_count": sum(item["branch_point_count"] for item in manifests),
        "sample_count": sum(item["sample_count"] for item in manifests),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "candidate_counts": dict(sorted(candidate_counts.items())),
        "checks": checks,
        "approved_for_reservation_counterfactual_training": all(checks.values()),
        "data_path": str(aggregate),
        "data_sha256": _sha256(aggregate),
        "scenario_manifests": manifests,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "scenario_manifests"},
            indent=2,
            sort_keys=True,
        )
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
