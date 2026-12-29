from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from src.training.artifact_registry import ArtifactRegistry


PROJECT_ROOT = Path(__file__).resolve().parent


def run_preflight(config_path: Path, output_dir: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Hierarchical Dreamer config must be a mapping.")
    if config["framework"]["primary"] != "jax":
        raise ValueError("This repository's reviewed DreamerV3 checkpoints require JAX.")
    if config["activation"]["sumo_online_control"] or config["activation"]["sumo_shadow_control"]:
        raise RuntimeError("Online and shadow control must remain disabled during architecture preflight.")
    if config["data_boundary"]["heldout_access_during_development"]:
        raise RuntimeError("Held-out seed100 access is forbidden during development.")
    paths = {
        "net_file": PROJECT_ROOT / config["map"]["net_file"],
        "movement_map": PROJECT_ROOT / config["map"]["movement_map"],
        "conflict_matrix": PROJECT_ROOT / config["map"]["conflict_matrix"],
        "phase_library": PROJECT_ROOT / config["map"]["phase_library"],
        "world_model_checkpoint": PROJECT_ROOT / config["world_model"]["checkpoint"],
        "official_dreamer": PROJECT_ROOT / config["framework"]["official_source"],
    }
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Preflight input is missing: {missing}")
    current_hashes = {name: _sha256(path) for name, path in paths.items()}
    m7_manifest_path = PROJECT_ROOT / "outputs" / "rule_baseline" / "m7_manifest.json"
    if not m7_manifest_path.exists():
        raise FileNotFoundError("The frozen M7 manifest is required for map compatibility checks.")
    m7_manifest = json.loads(m7_manifest_path.read_text(encoding="utf-8"))
    m7_hashes = m7_manifest["hashes"]
    compatibility_keys = {
        "net_file": "sumo_net",
        "movement_map": "movement_map",
        "conflict_matrix": "conflict_matrix",
        "phase_library": "phase_library",
    }
    mismatches = {
        current: {"current": current_hashes[current], "m7": m7_hashes[baseline]["sha256"]}
        for current, baseline in compatibility_keys.items()
        if current_hashes[current] != m7_hashes[baseline]["sha256"]
    }
    if mismatches:
        raise RuntimeError(f"M7 frozen input hash mismatch: {mismatches}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "stage": config["stage"],
        "status": "preflight_passed_no_training_started",
        "framework": "jax",
        "map_unchanged": not mismatches,
        "m7_manifest": str(m7_manifest_path),
        "m7_hash_mismatch_count": len(mismatches),
        "m7_authoritative_modules": [
            "CandidateGenerator",
            "RulePhaseSelector",
            "GrantManager",
            "HDVLawPolicy",
            "SafetyGate",
            "SUMOWaitController",
        ],
        "online_control_started": False,
        "sumo_started": False,
        "seed100_access_count": 0,
        "hashes": current_hashes,
    }
    (output_dir / "preflight_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "effective_config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return manifest


def run_architecture_status(config_path: Path, output_dir: Path) -> dict[str, Any]:
    preflight = run_preflight(config_path, output_dir)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    artifacts = ArtifactRegistry(PROJECT_ROOT, config).resolve_all()
    interface_path = PROJECT_ROOT / "outputs/hierarchical_dreamer/roadside_world_model_single_batch/run_manifest.json"
    roadside_wm_interface = _read_json_if_exists(interface_path)
    configured_artifacts = config.get("artifacts", {})
    shadow_gate_path = PROJECT_ROOT / str(
        configured_artifacts.get(
            "reservation_shadow_gate",
            "outputs/hierarchical_dreamer/shadow_gate_v2_20260810/shadow_gate.json",
        )
    )
    online_gate_path = PROJECT_ROOT / str(
        configured_artifacts.get(
            "reservation_online_canary_gate",
            "outputs/hierarchical_dreamer/online_canary_v2_20260810/online_canary_gate.json",
        )
    )
    stage4_gate_path = PROJECT_ROOT / str(
        configured_artifacts.get(
            "stage4_vlm_gate",
            "outputs/hierarchical_dreamer/stage4_longtail_local_qwen3b_strict_v2_20260810/stage4_gate.json",
        )
    )
    shadow_gate = _read_json_if_exists(shadow_gate_path)
    online_gate = _read_json_if_exists(online_gate_path)
    stage4_gate = _read_json_if_exists(stage4_gate_path)
    vlm_endpoint_configured = bool(
        config["vlm"].get("model") or os.environ.get(str(config["vlm"].get("model_env", "VLM_MODEL")))
    ) and bool(
        config["vlm"].get("endpoint")
        or os.environ.get(str(config["vlm"].get("endpoint_env", "VLM_ENDPOINT")))
    )
    local_vlm_available = (
        PROJECT_ROOT.parent / "wyt/model/Qwen2.5-VL-3B-Instruct-Traffic/config.json"
    ).is_file()
    modules = {
        "m7_5_rule_authority": {"status": "READY", "evidence": preflight["m7_manifest"]},
        "vehicle_world_model": _module(artifacts["vehicle_world_model"]),
        "vehicle_actor_critic": _module(artifacts["vehicle_actor_critic"]),
        "roadside_replay": _module(artifacts["roadside_replay"]),
        "roadside_world_model_interface": {
            "status": "INTERFACE_PASS" if roadside_wm_interface.get("all_hard_errors_zero") else "MISSING",
            "evidence": str(interface_path),
            "note": "A single-batch interface checkpoint is not a trained model.",
        },
        "roadside_world_model": _module(artifacts["roadside_world_model"]),
        "roadside_posterior_latents": _module(artifacts["roadside_posterior_latents"]),
        "candidate_phase_counterfactual_data": _module(artifacts["candidate_phase_counterfactual_data"]),
        "roadside_diffusion_dataset": _module(artifacts["roadside_diffusion_dataset"]),
        "roadside_diffusion": _module(artifacts["roadside_diffusion"]),
        "roadside_actor_critic": _module(artifacts["roadside_actor_critic"]),
        "vlm_system2": {
            "status": (
                "SEMANTIC_GATE_PASSED"
                if stage4_gate.get("vlm_semantic_passed")
                else "CONFIGURED"
                if vlm_endpoint_configured
                else "LOCAL_MODEL_AVAILABLE_SEMANTIC_GATE_FAILED"
                if local_vlm_available
                else "INTERFACE_READY_EXTERNAL_PROVIDER_MISSING"
            ),
            "external_provider_configured": vlm_endpoint_configured,
            "local_model_available": local_vlm_available,
        },
    }
    control_contract = dict(config.get("control_contract", {}))
    retraining_required = bool(
        control_contract.get("requires_retraining_after_contract_change", False)
    )
    if retraining_required:
        for name in (
            "vehicle_world_model",
            "vehicle_actor_critic",
            "roadside_replay",
            "roadside_world_model",
            "roadside_posterior_latents",
            "candidate_phase_counterfactual_data",
            "roadside_diffusion_dataset",
            "roadside_diffusion",
            "roadside_actor_critic",
        ):
            modules[name]["previous_status"] = modules[name]["status"]
            modules[name]["status"] = "STALE_INCOMPATIBLE_CONTROL_CONTRACT"
            modules[name]["reason"] = control_contract.get(
                "incompatible_checkpoint_reason"
            )
    ready_for_shadow = all(
        modules[name]["status"] in {"READY", "TRAINED_READY"}
        for name in (
            "m7_5_rule_authority",
            "vehicle_world_model",
            "vehicle_actor_critic",
            "roadside_replay",
            "roadside_world_model",
            "roadside_diffusion",
            "roadside_actor_critic",
        )
    )
    ready_for_online = bool(
        not retraining_required
        and online_gate.get("passed")
        and int(online_gate.get("episode_count", 0)) >= 20
        and online_gate.get("actual_model_control_observed")
        and online_gate.get("control_observation_schema")
        == control_contract.get("observation_schema")
    )
    status = {
        "stage": "hierarchical_dreamer_architecture_status",
        "modules": modules,
        "ready_for_sumo_shadow": ready_for_shadow,
        "shadow_gate_passed": bool(shadow_gate.get("passed")),
        "ready_for_sumo_online": ready_for_online,
        "online_canary_gate_passed": bool(online_gate.get("passed")),
        "stage4_fallback_safety_passed": bool(stage4_gate.get("fallback_safety_passed")),
        "stage4_vlm_semantic_passed": bool(stage4_gate.get("vlm_semantic_passed")),
        "sumo_started": bool(
            int(shadow_gate.get("episode_count", 0))
            or int(online_gate.get("episode_count", 0))
        ),
        "default_online_control_enabled": bool(config["activation"]["sumo_online_control"]),
        "control_contract": control_contract,
        "retraining_required": retraining_required,
        "seed100_access_count": 0,
        "validation_gates": {
            "shadow": str(shadow_gate_path),
            "online_canary": str(online_gate_path),
            "stage4_longtail": str(stage4_gate_path),
        },
        "next_required_artifacts": [
            name for name in ("vehicle_actor_critic", "roadside_diffusion", "roadside_actor_critic")
            if modules[name]["status"] not in {"READY", "TRAINED_READY"}
        ]
        + ([] if stage4_gate.get("vlm_semantic_passed") else ["stage4_vlm_semantic_gate"]),
    }
    (output_dir / "architecture_status.json").write_text(json.dumps(status, indent=2, sort_keys=True), encoding="utf-8")
    return status


def _module(record: Any) -> dict[str, Any]:
    payload = {
        "status": record.status,
        "evidence": str(record.path) if record.path else None,
        "reason": record.reason,
    }
    for key in (
        "transition_count",
        "sample_count",
        "global_step",
        "seed100_access_count",
        "eligible_for_control_review",
    ):
        if key in record.manifest:
            payload[key] = record.manifest[key]
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_dir():
        for item in sorted(
            value
            for value in path.rglob("*")
            if value.is_file() and "__pycache__" not in value.parts and value.suffix not in {".pyc", ".pyo"}
        ):
            digest.update(str(item.relative_to(path)).encode("utf-8"))
            digest.update(item.read_bytes())
    else:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def run_diffusion_training(
    config_path: Path,
    output_dir: Path,
    *,
    dataset_path: Path | None = None,
    updates: int | None = None,
) -> dict[str, Any]:
    from src.models.diffusion_jax import JAXDiffusionConfig
    from src.training.diffusion_training import (
        DiffusionOfflineTrainingConfig,
        train_diffusion_full_offline,
    )

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not config["activation"].get("formal_training"):
        raise RuntimeError("Formal training is disabled by configuration.")
    section = config["diffusion"]
    training = config["training"]["diffusion"]
    model_config = JAXDiffusionConfig(
        condition_dimension=int(config["roadside_world_model"]["latent_dimension"])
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
    dataset = dataset_path or (
        PROJECT_ROOT / str(config["artifacts"]["roadside_diffusion_dataset"])
    ).parent
    return train_diffusion_full_offline(
        dataset_path=dataset,
        output_dir=output_dir,
        model_config=model_config,
        training_config=DiffusionOfflineTrainingConfig(
            updates=int(updates or training["updates"]),
            batch_size=int(training["batch_size"]),
            evaluation_interval=int(training["evaluation_interval"]),
            validation_batches=int(training["validation_batches"]),
            early_stop_patience=int(training["early_stop_patience"]),
            minimum_relative_improvement=float(training["minimum_relative_improvement"]),
        ),
    )


def run_roadside_actor_training(
    config_path: Path,
    output_dir: Path,
    *,
    replay_dir: Path | None = None,
    latent_dir: Path | None = None,
    updates: int | None = None,
) -> dict[str, Any]:
    from src.training.roadside_actor_training import (
        RoadsideActorOfflineTrainingConfig,
        train_roadside_actor_full_offline,
    )

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not config["activation"].get("formal_training"):
        raise RuntimeError("Formal training is disabled by configuration.")
    training = config["training"]["roadside_actor"]
    replay = replay_dir or (PROJECT_ROOT / str(config["artifacts"]["roadside_replay"])).parent
    latent = latent_dir or (
        PROJECT_ROOT / str(config["artifacts"]["roadside_posterior_latents"])
    ).parent
    return train_roadside_actor_full_offline(
        replay_dir=replay,
        latent_dir=latent,
        output_dir=output_dir,
        training_config=RoadsideActorOfflineTrainingConfig(
            updates=int(updates or training["updates"]),
            batch_size=int(training["batch_size"]),
            evaluation_interval=int(training["evaluation_interval"]),
            validation_batches=int(training["validation_batches"]),
            early_stop_patience=int(training["early_stop_patience"]),
            discount=float(training["discount"]),
        ),
    )


def run_curriculum_gate(
    config_path: Path,
    output_dir: Path,
    *,
    metrics_path: Path,
) -> dict[str, Any]:
    from dataclasses import asdict

    from src.curriculum.stage_manager import StageManager, StageMetrics

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    state_path = PROJECT_ROOT / str(config["curriculum"]["state_path"])
    manager = StageManager.restore(state_path) if state_path.is_file() else StageManager()
    metrics = StageMetrics(**json.loads(metrics_path.read_text(encoding="utf-8")))
    decision = manager.evaluate(metrics)
    if decision.passed:
        manager.advance(decision)
        manager.save(state_path)
    payload = {
        "stage": asdict(manager.current),
        "metrics": asdict(metrics),
        "decision": asdict(decision),
        "state_path": str(state_path),
        "no_training_or_sumo_started": True,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "curriculum_gate.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Hierarchical Dreamer guarded entry point")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "hierarchical_dreamer.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "hierarchical_dreamer" / "preflight")
    parser.add_argument(
        "--mode",
        choices=(
            "preflight",
            "status",
            "pipeline",
            "train_diffusion",
            "train_roadside_actor",
            "curriculum_gate",
            "curriculum_audit",
            "curriculum_sumo_acceptance",
            "approve_control_model",
            "completion_audit",
        ),
        default="preflight",
    )
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--latent-dir", type=Path)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--stage-id", type=int)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--approval-kind", choices=("roadside_diffusion", "roadside_actor_critic"))
    parser.add_argument("--training-run-dir", type=Path)
    parser.add_argument("--validation-gate", type=Path)
    args = parser.parse_args()
    if args.mode == "curriculum_audit":
        from src.training.curriculum_acceptance import audit_curriculum_contracts

        manifest = audit_curriculum_contracts(PROJECT_ROOT)
        args.output_dir.resolve().mkdir(parents=True, exist_ok=True)
        (args.output_dir.resolve() / "curriculum_contract_audit.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
    elif args.mode == "curriculum_sumo_acceptance":
        if args.stage_id is None:
            parser.error("--stage-id is required for curriculum_sumo_acceptance")
        from src.training.curriculum_acceptance import run_rule_safety_acceptance

        manifest = run_rule_safety_acceptance(
            project_root=PROJECT_ROOT,
            stage_id=args.stage_id,
            episodes=args.episodes,
            output_dir=args.output_dir.resolve(),
        )
    elif args.mode == "train_diffusion":
        manifest = run_diffusion_training(
            args.config.resolve(),
            args.output_dir.resolve(),
            dataset_path=args.dataset.resolve() if args.dataset else None,
            updates=args.updates,
        )
    elif args.mode == "train_roadside_actor":
        manifest = run_roadside_actor_training(
            args.config.resolve(),
            args.output_dir.resolve(),
            replay_dir=args.replay_dir.resolve() if args.replay_dir else None,
            latent_dir=args.latent_dir.resolve() if args.latent_dir else None,
            updates=args.updates,
        )
    elif args.mode == "curriculum_gate":
        if args.metrics is None:
            parser.error("--metrics is required for curriculum_gate")
        manifest = run_curriculum_gate(
            args.config.resolve(), args.output_dir.resolve(), metrics_path=args.metrics.resolve()
        )
    elif args.mode == "approve_control_model":
        if not (args.approval_kind and args.training_run_dir and args.validation_gate):
            parser.error(
                "--approval-kind, --training-run-dir and --validation-gate are required"
            )
        from src.training.control_approval import approve_control_checkpoint

        manifest = approve_control_checkpoint(
            kind=args.approval_kind,
            training_run_dir=args.training_run_dir.resolve(),
            validation_gate_path=args.validation_gate.resolve(),
            output_dir=args.output_dir.resolve(),
        )
    elif args.mode == "pipeline":
        from src.training.hierarchical_pipeline import build_pipeline_status

        status = run_architecture_status(args.config.resolve(), args.output_dir.resolve())
        manifest = build_pipeline_status(
            project_root=PROJECT_ROOT,
            architecture_status=status,
            output_dir=args.output_dir.resolve(),
        )
    elif args.mode == "completion_audit":
        from src.evaluation.hierarchical_completion_audit import generate_completion_audit

        manifest = generate_completion_audit(
            project_root=PROJECT_ROOT,
            output_dir=args.output_dir.resolve(),
        )
    elif args.mode == "status":
        manifest = run_architecture_status(args.config.resolve(), args.output_dir.resolve())
    else:
        manifest = run_preflight(args.config.resolve(), args.output_dir.resolve())
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
