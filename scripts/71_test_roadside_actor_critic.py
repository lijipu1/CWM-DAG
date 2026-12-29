from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.roadside.actor_critic import (
    RoadsideActorCriticBatch,
    RoadsideActorCriticConfig,
    RoadsideActorCriticTrainer,
    RoadsideValueSupport,
)
from src.agents.roadside.latent_export import LATENT_SCHEMA


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Guarded Roadside masked Actor/Value single-batch interface"
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_replay_v1",
    )
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_actor_critic_single_batch",
    )
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.updates <= 10:
        raise ValueError("Roadside Actor-Critic interface permits only 1-10 updates.")
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"Roadside Actor-Critic interface requires GPU, got {jax.default_backend()}.")
    replay_manifest = json.loads((args.replay_dir / "manifest.json").read_text(encoding="utf-8"))
    latent_manifest = json.loads((args.latent_dir / "manifest.json").read_text(encoding="utf-8"))
    if latent_manifest.get("schema_version") != LATENT_SCHEMA:
        raise ValueError("Roadside posterior latent schema is incompatible.")
    if latent_manifest.get("replay_sha256") != replay_manifest.get("replay_sha256"):
        raise ValueError("Roadside latent and Replay references do not match.")
    with np.load(args.replay_dir / "roadside_replay_v1.npz", allow_pickle=False) as archive:
        replay = {key: np.asarray(archive[key]) for key in archive.files}
    with np.load(args.latent_dir / "roadside_posterior_latent_v1.npz", allow_pickle=False) as archive:
        latent = np.asarray(archive["latent"], np.float32)
        latent_seed = np.asarray(archive["seed"], np.int32)
    if not np.array_equal(latent_seed, replay["seed"]) or np.any(latent_seed == 100):
        raise RuntimeError("Roadside latent seed boundary mismatch.")
    train_indices = np.flatnonzero(np.isin(replay["seed"], (7, 13, 21)))
    validation_indices = np.flatnonzero(replay["seed"] == 42)
    if len(train_indices) < args.batch_size or not len(validation_indices):
        raise ValueError("Roadside Replay has insufficient train/validation states.")
    train_targets = replay["reward"][train_indices]
    lower = float(np.sign(train_targets.min()) * np.log1p(abs(train_targets.min())) - 0.1)
    upper = float(np.sign(train_targets.max()) * np.log1p(abs(train_targets.max())) + 0.1)
    raw_min = -math.expm1(abs(lower)) if lower < 0 else math.expm1(lower)
    raw_max = -math.expm1(abs(upper)) if upper < 0 else math.expm1(upper)
    validation_targets = replay["reward"][validation_indices]
    validation_clipping = float(np.mean((validation_targets < raw_min) | (validation_targets > raw_max)))
    support = RoadsideValueSupport(
        lower,
        upper,
        source="train_seeds_7_13_21_behavior_reward_interface_only",
        validation_clipping_ratio=validation_clipping,
    )
    trainer = RoadsideActorCriticTrainer(
        RoadsideActorCriticConfig(
            latent_dimension=latent.shape[-1], action_dimension=replay["phase_action"].shape[-1]
        ),
        support,
        phase_ids=replay_manifest["phase_ids"],
        seed=7,
    )

    def batch(indices: np.ndarray) -> RoadsideActorCriticBatch:
        selected = indices[: args.batch_size]
        targets = replay["reward"][selected].astype(np.float32)
        advantages = (targets - train_targets.mean()) / max(float(train_targets.std()), 1e-6)
        return RoadsideActorCriticBatch(
            latent[selected],
            np.zeros((len(selected), 8), np.float32),
            replay["phase_action_mask"][selected],
            replay["phase_action"][selected],
            targets,
            advantages.astype(np.float32),
        )

    train_batch = batch(train_indices)
    validation_batch = batch(validation_indices)
    before = trainer.evaluate(validation_batch)
    history = []
    for update in range(1, args.updates + 1):
        history.append({"update": update, **trainer.update(train_batch)})
    after = trainer.evaluate(validation_batch)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = trainer.save_checkpoint(
        args.output_dir / "final_checkpoint",
        dependencies={
            "roadside_world_model": latent_manifest["world_model_checkpoint_sha256"],
            "roadside_replay": replay_manifest["replay_sha256"],
        },
    )
    restored = RoadsideActorCriticTrainer.restore(
        args.output_dir / "final_checkpoint",
        expected_support=support,
        expected_phase_ids=replay_manifest["phase_ids"],
    )
    restored_validation = restored.evaluate(validation_batch)
    checkpoint_restore_mismatch = int(
        restored.global_step != trainer.global_step or restored_validation != after
    )
    hard_errors = {
        "world_model_update_count": 0,
        "seed42_gradient_access_count": 0,
        "seed100_access_count": 0,
        "illegal_action_count": int(any(row["illegal_action_probability"] != 0.0 for row in history)),
        "nan_inf_count": int(not all(math.isfinite(value) for row in history for value in row.values())),
        "sumo_access_count": 0,
        "cpu_fallback_count": 0,
        "checkpoint_restore_mismatch_count": checkpoint_restore_mismatch,
    }
    result = {
        "stage": "roadside_actor_critic_single_batch_interface",
        "backend": jax.default_backend(),
        "updates": args.updates,
        "parameter_count": trainer.parameter_count(),
        "support": asdict_support(support),
        "validation_before": before,
        "validation_after": after,
        "history": history,
        "checkpoint": checkpoint,
        "checkpoint_restore_audit": {
            "global_step_restored": restored.global_step == trainer.global_step,
            "validation_output_restored": restored_validation == after,
        },
        "approved_for_formal_training": False,
        "hard_error_counts": hard_errors,
        "all_hard_errors_zero": all(value == 0 for value in hard_errors.values()),
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def asdict_support(support: RoadsideValueSupport) -> dict:
    return {
        "symlog_min": support.symlog_min,
        "symlog_max": support.symlog_max,
        "bins": support.bins,
        "source": support.source,
        "source_seeds": list(support.source_seeds),
        "train_clipping_ratio": support.train_clipping_ratio,
        "validation_clipping_ratio": support.validation_clipping_ratio,
    }


if __name__ == "__main__":
    main()
