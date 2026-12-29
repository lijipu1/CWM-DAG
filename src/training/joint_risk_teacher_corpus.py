from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Sequence

import yaml

from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.control.joint_coordination_controller import JointCoordinationController
from src.traffic.joint_seed_contract import (
    JOINT_RISK_V2_DESIGN_SEED,
    JOINT_RISK_V2_FORMAL_GATE_SEED,
    JOINT_RISK_V2_GRADIENT_SEEDS,
    JOINT_RISK_V2_PRE_GATE_SEEDS,
    validate_joint_seed_access,
)
from src.training.joint_teacher_acceptance import (
    JointTeacherGateConfig,
    _compact_summary,
    _seed_config,
    evaluate_joint_teacher_episode,
    merge_joint_teacher_replays,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


JOINT_RISK_TEACHER_CORPUS_SCHEMA = "joint_risk_teacher_development_corpus_v2"


def run_joint_risk_teacher_corpus(
    *,
    project_root: Path,
    base_config_path: Path,
    output_dir: Path,
    seeds: Sequence[int] = JOINT_RISK_V2_PRE_GATE_SEEDS,
    demand_duration_seconds: float = 300.0,
    gate: JointTeacherGateConfig | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Collect pre-gate teacher episodes without touching the formal gate seed."""

    root = Path(project_root).resolve()
    base_path = Path(base_config_path).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values or len(set(seed_values)) != len(seed_values):
        raise ValueError("Risk-v2 teacher seeds must be non-empty and unique.")
    for seed in seed_values:
        validate_joint_seed_access(seed, allowed_seeds=JOINT_RISK_V2_PRE_GATE_SEEDS)
    if JOINT_RISK_V2_FORMAL_GATE_SEED in seed_values:
        raise RuntimeError("Formal risk-v2 seed cannot be accessed before freeze.")
    if demand_duration_seconds <= 0.0:
        raise ValueError("Risk-v2 demand duration must be positive.")

    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("Risk-v2 teacher base config must be a mapping.")
    if float(base.get("target_vehicles_per_hour", -1.0)) != 1400.0:
        raise ValueError("Risk-v2 teacher demand must remain fixed at 1400 veh/h.")
    if float(base.get("icv_penetration", -1.0)) != 0.8:
        raise ValueError("Risk-v2 teacher penetration must remain fixed at 80%.")

    gate = gate or JointTeacherGateConfig()
    runner = RuleEpisodeRunner(root)
    episodes: list[dict[str, Any]] = []
    accepted_gradient_replays: dict[int, tuple[Path, Path]] = {}
    for seed in seed_values:
        seed_dir = output / f"seed_{seed}"
        sumo_dir = seed_dir / "sumo"
        raw = _seed_config(base, seed=seed, seed_dir=seed_dir, sumo_dir=sumo_dir)
        raw["run_type"] = "joint_risk_v2_teacher_development"
        raw["simulation_seconds"] = float(demand_duration_seconds)
        coordination = raw["rule_baseline"]["overrides"]["coordination"]
        coordination["joint_replay_scenario_id"] = (
            f"joint_risk_v2_teacher_p080_seed{seed}"
        )
        # Long mixed-traffic episodes must preserve finite native-HDV service
        # and already-open SUMO opportunities. Both mechanisms remain ICV-only:
        # HDVs receive no command and non-conflicting ICVs continue concurrently.
        coordination["native_hdv_service_protection"] = True
        coordination["native_hdv_service_stopline_distance_m"] = 12.0
        coordination["no_regret_late_binding"] = True
        config_path = seed_dir / "joint_teacher_config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        gate_path = seed_dir / "teacher_gate.json"
        replay_path = sumo_dir / "roadside_joint_replay_v1.npz"
        replay_manifest_path = sumo_dir / "roadside_joint_replay_manifest.json"
        if (
            resume
            and gate_path.is_file()
            and config_path.is_file()
            and replay_path.is_file()
            and replay_manifest_path.is_file()
        ):
            existing = json.loads(gate_path.read_text(encoding="utf-8"))
            if int(existing.get("seed", -1)) != seed:
                raise ValueError(f"Existing teacher gate seed differs for seed {seed}.")
            decision = dict(existing["decision"])
            compact = dict(existing.get("summary") or {})
        else:
            config_path.write_text(
                yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            supervisor = TrainingSupervisor(
                seed_dir / "supervision",
                SupervisorConfig(
                    deadlock_speed_threshold=0.1,
                    deadlock_consecutive_steps=120,
                    maximum_icv_wait_seconds=30.0,
                    unnecessary_wait_consecutive_steps=25,
                    authorized_stop_consecutive_steps=25,
                ),
            )
            try:
                summary = runner.run(
                    config_path,
                    controller_factory=JointCoordinationController,
                    supervisor=supervisor,
                )
                decision = evaluate_joint_teacher_episode(summary, gate)
                compact = _compact_summary(summary)
            except Exception as error:  # Keep an auditable result for every seed.
                compact = {}
                decision = {
                    "passed": False,
                    "checks": {"episode_runtime_completed": False},
                    "failed_checks": ["episode_runtime_completed"],
                    "metrics": {},
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                }
        if bool(decision.get("passed")) and seed in JOINT_RISK_V2_GRADIENT_SEEDS:
            accepted_gradient_replays[seed] = (replay_path, replay_manifest_path)
        episode = {
            "seed": seed,
            "split": (
                "design"
                if seed == JOINT_RISK_V2_DESIGN_SEED
                else "gradient"
            ),
            "config_path": str(config_path),
            "output_dir": str(sumo_dir),
            "decision": decision,
            "summary": compact,
        }
        episodes.append(episode)
        (seed_dir / "teacher_gate.json").write_text(
            json.dumps(episode, indent=2, sort_keys=True), encoding="utf-8"
        )

    all_passed = all(bool(row["decision"]["passed"]) for row in episodes)
    complete_gradient_corpus = tuple(
        seed for seed in JOINT_RISK_V2_GRADIENT_SEEDS if seed in seed_values
    ) == JOINT_RISK_V2_GRADIENT_SEEDS
    all_gradient_gates_passed = complete_gradient_corpus and all(
        bool(row["decision"]["passed"])
        for row in episodes
        if int(row["seed"]) in JOINT_RISK_V2_GRADIENT_SEEDS
    )
    corpus_manifest = None
    if (
        all_gradient_gates_passed
        and len(accepted_gradient_replays) == len(JOINT_RISK_V2_GRADIENT_SEEDS)
    ):
        corpus_manifest = merge_joint_teacher_replays(
            [accepted_gradient_replays[seed] for seed in JOINT_RISK_V2_GRADIENT_SEEDS],
            output_dir=output / "gradient_corpus",
            expected_seeds=JOINT_RISK_V2_GRADIENT_SEEDS,
            train_seeds=JOINT_RISK_V2_GRADIENT_SEEDS,
            validation_seed=None,
        )
    report = {
        "schema_version": JOINT_RISK_TEACHER_CORPUS_SCHEMA,
        "base_config_path": str(base_path),
        "gate": asdict(gate),
        "gradient_seeds": list(JOINT_RISK_V2_GRADIENT_SEEDS),
        "collected_gradient_seeds": [
            seed for seed in seed_values if seed in JOINT_RISK_V2_GRADIENT_SEEDS
        ],
        "design_seed": JOINT_RISK_V2_DESIGN_SEED,
        "design_seed_access_count": int(JOINT_RISK_V2_DESIGN_SEED in seed_values),
        "formal_gate_seed_access_count": 0,
        "seed100_access_count": 0,
        "demand_duration_seconds": float(demand_duration_seconds),
        "episode_count": len(episodes),
        "accepted_episode_count": sum(
            int(row["decision"]["passed"]) for row in episodes
        ),
        "all_teacher_gates_passed": all_passed,
        "all_gradient_teacher_gates_passed": all_gradient_gates_passed,
        "eligible_for_risk_v2_counterfactual_generation": bool(
            all_gradient_gates_passed and corpus_manifest is not None
        ),
        "gradient_corpus_manifest": corpus_manifest,
        "episodes": episodes,
    }
    (output / "acceptance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report
