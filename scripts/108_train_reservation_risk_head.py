#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.diffusion_dataset import _directory_hash  # noqa: E402
from src.models.reservation_risk_head import (  # noqa: E402
    ReservationRiskHeadConfig,
    ReservationRiskHeadTrainer,
    risk_head_inputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the supervised risk head attached to reservation Diffusion."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--diffusion-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--evaluation-interval", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError("Formal reservation risk-head training requires GPU.")
    dataset = args.dataset.resolve()
    dataset_manifest = json.loads(
        (dataset / "manifest.json").read_text(encoding="utf-8")
    )
    diffusion_manifest = json.loads(
        (args.diffusion_checkpoint / "manifest.json").read_text(encoding="utf-8")
    )
    source_hash = _directory_hash(
        dataset, tuple(dataset_manifest["content_files"])
    )
    if diffusion_manifest["dataset_metadata"]["source_sha256"] != source_hash:
        raise ValueError("Risk head and Diffusion checkpoint dataset hashes differ.")
    latent = np.load(dataset / "rssm_latent.npy", mmap_mode="r")
    plan = np.load(dataset / "phase_embedding.npy", mmap_mode="r")
    agents = np.load(dataset / "agent_condition.npy", mmap_mode="r")
    mask = np.load(dataset / "agent_mask.npy", mmap_mode="r")
    conflict_pair_mask = np.load(
        dataset / "conflict_pair_mask.npy", mmap_mode="r"
    )
    seed_array = np.load(dataset / "seed.npy", mmap_mode="r")
    target = np.load(
        dataset / "conflict_overlap_by_horizon.npy", mmap_mode="r"
    ).any(axis=1).astype(np.float32)
    features = risk_head_inputs(
        latent, plan, agents, mask, conflict_pair_mask
    )
    train_indices = np.flatnonzero(np.isin(seed_array, (7, 13, 21)))
    validation_indices = np.flatnonzero(seed_array == 42)
    config = ReservationRiskHeadConfig(
        latent_dimension=latent.shape[-1],
        plan_dimension=plan.shape[-1],
        maximum_agents=agents.shape[1],
        agent_condition_dimension=agents.shape[2],
        positive_weight=float(
            np.sum(target[train_indices] == 0.0)
            / max(np.sum(target[train_indices] == 1.0), 1)
        ),
    )
    trainer = ReservationRiskHeadTrainer(config, seed=args.seed)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dependencies = {
        "dataset_source_sha256": source_hash,
        "diffusion_checkpoint_sha256": diffusion_manifest["checkpoint_sha256"],
        "label_semantics": "future_25_step_conflict_overlap_any",
    }
    initial = trainer.evaluate(features[validation_indices], target[validation_indices])
    best = dict(initial)
    best_step = 0
    patience = 0
    rng = np.random.default_rng(args.seed)
    history: list[dict[str, float | int]] = []
    for update in range(1, args.updates + 1):
        selected = rng.choice(train_indices, args.batch_size, replace=True)
        train_metrics = trainer.update(features[selected], target[selected])
        if update == 1 or update % args.evaluation_interval == 0:
            validation = trainer.evaluate(
                features[validation_indices], target[validation_indices]
            )
            row = {
                "step": trainer.global_step,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"validation_{key}": value for key, value in validation.items()},
            }
            history.append(row)
            if validation["roc_auc"] > best["roc_auc"] + 0.002:
                best = dict(validation)
                best_step = trainer.global_step
                patience = 0
                trainer.save_checkpoint(output / "best_checkpoint", dependencies=dependencies)
            else:
                patience += 1
            if patience >= args.patience:
                break
    final = trainer.evaluate(features[validation_indices], target[validation_indices])
    trainer.save_checkpoint(output / "final_checkpoint", dependencies=dependencies)
    if not (output / "best_checkpoint/manifest.json").is_file():
        trainer.save_checkpoint(output / "best_checkpoint", dependencies=dependencies)
        best, best_step = dict(final), trainer.global_step
    result = {
        "schema_version": "reservation_diffusion_risk_head_training_v1",
        "backend": jax.default_backend(),
        "initial_validation": initial,
        "best_validation": best,
        "best_step": best_step,
        "final_validation": final,
        "final_step": trainer.global_step,
        "train_sample_count": int(len(train_indices)),
        "validation_sample_count": int(len(validation_indices)),
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "all_metrics_finite": all(
            math.isfinite(value) for value in (*best.values(), *final.values())
        ),
        "eligible_for_calibration": bool(best["roc_auc"] > initial["roc_auc"]),
        "approved_for_control": False,
        "dependencies": dependencies,
    }
    if history:
        with (output / "training_history.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
    (output / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
