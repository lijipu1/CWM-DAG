from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.roadside.world_model_training import (  # noqa: E402
    formal_world_model_review_checks,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Approve a reviewed Roadside World Model")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    target = args.target.resolve()
    run = json.loads((source / "run_manifest.json").read_text())
    manifest = json.loads((source / "best_checkpoint/manifest.json").read_text())
    validation_history = (
        source / "seed42_validation_history.csv"
        if (source / "seed42_validation_history.csv").is_file()
        else source / "internal_validation_history.csv"
    )
    rows = list(csv.DictReader(validation_history.open()))
    best = next(row for row in rows if int(row["global_step"]) == int(run["best_step"]))
    hard_errors = run.get("hard_error_counts") or {}
    current_review_checks = formal_world_model_review_checks(run)
    checks = {
        "eligible_for_review": bool(all(current_review_checks.values())),
        "all_hard_errors_zero": bool(run["all_hard_errors_zero"]),
        "best_is_not_final_diverged_checkpoint": int(run["best_step"]) < int(run["final_step"]),
        "best_total_loss_improved": float(best["total_model_loss"]) < float(run["initial_validation"]["total_model_loss"]),
        "best_kl_below_1_2": float(best["dynamics_kl_loss"]) < 1.2,
        "seed100_access_zero": int(run["seed100_access_count"]) == 0,
        "validation_rows_excluded_from_gradient": int(
            hard_errors.get("validation_row_gradient_access_count", 0)
        )
        == 0,
        "formal_gate_seed_access_zero": int(
            hard_errors.get("formal_gate_seed_access_count", 0)
        )
        == 0,
        "validation_sequence_overlap_zero": int(
            run.get("validation_sequence_overlap_count", 0)
        )
        == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Roadside checkpoint review failed: {checks}")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "best_checkpoint/checkpoint.pkl", target / "checkpoint.pkl")
    approved = {
        **manifest,
        "approved_for_downstream": True,
        "eligible_for_downstream_review": True,
        "review_checks": checks,
        "validation_metrics": {
            key: float(value) for key, value in best.items() if key != "global_step"
        },
        "validation_strategy": run.get("validation_strategy", "independent_seed"),
        "training_seeds": run.get("training_seeds", [7, 13, 21]),
        "validation_seeds": run.get("validation_seeds", [42]),
        "formal_gate_seed_access_count": int(
            hard_errors.get("formal_gate_seed_access_count", 0)
        ),
        "source_run": str(source.relative_to(ROOT)),
        "review_contract": {
            "name": "distributional_safety_event_review_v2",
            "persisted_legacy_eligibility": bool(
                run.get("eligible_for_downstream_review", False)
            ),
            "recomputed_checks": current_review_checks,
        },
    }
    (target / "manifest.json").write_text(json.dumps(approved, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(approved, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
