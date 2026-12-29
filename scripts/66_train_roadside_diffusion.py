from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.diffusion_dataset import load_diffusion_dataset
from src.models.diffusion_jax import JAXConditionalDiffusionTrainer, JAXDiffusionConfig
from src.training.diffusion_training import (
    DiffusionOfflineTrainingConfig,
    train_diffusion_full_offline,
)


def _model_config(config: dict, dataset: Path) -> JAXDiffusionConfig:
    section = config["diffusion"]
    dataset_manifest = (
        json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
        if dataset.is_dir()
        else {}
    )
    return JAXDiffusionConfig(
        condition_dimension=int(config["roadside_world_model"]["latent_dimension"])
        + int(section["phase_embedding_dimension"]),
        horizon=int(section["horizon"]),
        maximum_agents=int(section["maximum_agents"]),
        trajectory_dimensions=int(section["trajectory_dimensions"]),
        agent_condition_dimension=int(
            dataset_manifest.get("config", {}).get(
                "agent_condition_dimension",
                section.get("agent_condition_dimension", 0),
            )
        ),
        trajectory_position_semantics=str(
            dataset_manifest.get("config", {}).get(
                "trajectory_position_semantics",
                "absolute_normalized_junction",
            )
        ),
        hidden_dimensions=tuple(int(value) for value in section["hidden_dimensions"]),
        time_embedding_dimension=int(section["time_embedding_dimension"]),
        diffusion_steps=int(section["diffusion_steps"]),
        beta_start=float(section["beta_start"]),
        beta_end=float(section["beta_end"]),
        learning_rate=float(section["learning_rate"]),
        gradient_clip=float(section["gradient_clip"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Guarded offline Roadside conditional Diffusion trainer")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "hierarchical_dreamer.yaml")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "hierarchical_dreamer" / "diffusion_single_batch")
    parser.add_argument(
        "--mode", choices=("preflight", "single_batch", "full_offline"), default="preflight"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--evaluation-interval", type=int, default=50)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--minimum-relative-improvement", type=float, default=0.005)
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    dataset_path = args.dataset.resolve()
    model_config = _model_config(config, dataset_path)
    dataset = load_diffusion_dataset(dataset_path, model_config)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = dataset.audit()
    if not audit["approved_for_candidate_phase_risk_training"]:
        raise RuntimeError(
            "Diffusion dataset is not approved for candidate-phase risk training; "
            "executed behavior phases alone are insufficient."
        )
    manifest = {
        "stage": "roadside_diffusion_offline_preflight",
        "mode": args.mode,
        "dataset": audit,
        "model_config": model_config.__dict__,
        "world_model_updated": False,
        "actor_updated": False,
        "sumo_started": False,
        "seed100_access_count": 0,
    }
    if args.mode == "full_offline":
        result = train_diffusion_full_offline(
            dataset_path=args.dataset.resolve(),
            output_dir=output_dir,
            model_config=model_config,
            training_config=DiffusionOfflineTrainingConfig(
                updates=args.updates,
                batch_size=args.batch_size,
                evaluation_interval=args.evaluation_interval,
                validation_batches=args.validation_batches,
                early_stop_patience=args.early_stop_patience,
                minimum_relative_improvement=args.minimum_relative_improvement,
            ),
            seed=args.seed,
            resume_checkpoint=args.resume_checkpoint.resolve() if args.resume_checkpoint else None,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if args.mode == "single_batch":
        import jax

        if jax.default_backend() != "gpu":
            raise RuntimeError(f"Diffusion single-batch requires GPU, got {jax.default_backend()}.")
        trainer = JAXConditionalDiffusionTrainer(model_config, seed=args.seed)
        train_indices = dataset.train_indices[: args.batch_size]
        validation_indices = dataset.validation_indices[: args.batch_size]
        if len(train_indices) != args.batch_size or not len(validation_indices):
            raise ValueError("Dataset does not contain enough train/validation samples.")
        before = trainer.evaluate(dataset.batch(validation_indices), seed=args.seed)
        update = trainer.update(dataset.batch(train_indices))
        after = trainer.evaluate(dataset.batch(validation_indices), seed=args.seed)
        checkpoint = trainer.save_checkpoint(
            output_dir / "checkpoint",
            dataset_metadata={"source_sha256": dataset.source_sha256, "train_seeds": [7, 13, 21], "validation_seed": 42},
        )
        manifest.update(
            {
                "stage": "roadside_diffusion_single_batch",
                "backend": jax.default_backend(),
                "validation_before": before,
                "train_update": update,
                "validation_after": after,
                "checkpoint": checkpoint,
            }
        )
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
