from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.diffusion_dataset_builder import build_roadside_diffusion_dataset
from src.models.diffusion_jax import JAXDiffusionConfig


def _config(payload: dict) -> JAXDiffusionConfig:
    section = payload["diffusion"]
    return JAXDiffusionConfig(
        condition_dimension=int(payload["roadside_world_model"]["latent_dimension"])
        + int(section["phase_embedding_dimension"]),
        horizon=int(section["horizon"]),
        maximum_agents=int(section["maximum_agents"]),
        trajectory_dimensions=int(section["trajectory_dimensions"]),
        hidden_dimensions=tuple(int(value) for value in section["hidden_dimensions"]),
        time_embedding_dimension=int(section["time_embedding_dimension"]),
        diffusion_steps=int(section["diffusion_steps"]),
        beta_start=float(section["beta_start"]),
        beta_end=float(section["beta_end"]),
        learning_rate=float(section["learning_rate"]),
        gradient_clip=float(section["gradient_clip"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Roadside phase-conditioned trajectory dataset from frozen M7.5 logs"
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/hierarchical_dreamer.yaml"
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_replay_v1",
    )
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/rule_baseline_formal/scenarios",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_diffusion_dataset_v1",
    )
    parser.add_argument("--maximum-samples", type=int)
    args = parser.parse_args()
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = build_roadside_diffusion_dataset(
        replay_path=args.replay_dir / "roadside_replay_v1.npz",
        replay_manifest_path=args.replay_dir / "manifest.json",
        latent_path=args.latent_dir / "roadside_posterior_latent_v1.npz",
        latent_manifest_path=args.latent_dir / "manifest.json",
        scenarios_dir=args.scenarios_dir,
        phase_library_path=PROJECT_ROOT / payload["map"]["phase_library"],
        network_path=PROJECT_ROOT / payload["map"]["net_file"],
        output_dir=args.output_dir,
        config=_config(payload),
        maximum_samples=args.maximum_samples,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
