from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from src.agents.roadside.joint_replay import (
    JOINT_ACTION_SEMANTICS,
    JOINT_POSTERIOR_ACTION_SEMANTICS,
    JOINT_REPLAY_SCHEMA,
)
from src.agents.roadside.joint_observation import JOINT_OBSERVATION_SCHEMA
from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.control.joint_coordination_controller import JointCoordinationController
from src.training.supervisor import SupervisorConfig, TrainingSupervisor


JOINT_TEACHER_ACCEPTANCE_SCHEMA = "joint_teacher_acceptance_v1"
JOINT_TEACHER_CORPUS_SCHEMA = "roadside_joint_replay_v1_causal"
TRAIN_SEEDS = (7, 13, 21)
VALIDATION_SEED = 42
DEVELOPMENT_SEEDS = (*TRAIN_SEEDS, VALIDATION_SEED)
MINIMUM_ACCEPTANCE_COOLDOWN_SECONDS = 60.0
CURRICULUM_STAGE_BY_FIXED_PENETRATION = {
    10: 3,
    20: 4,
    40: 5,
    60: 6,
    80: 7,
    100: 8,
}


@dataclass(frozen=True)
class JointTeacherGateConfig:
    minimum_completion_rate: float = 0.95
    minimum_no_stop_plan_rate: float = 0.20
    maximum_average_waiting_seconds: float = 8.0
    maximum_avoidable_icv_wait_seconds: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_completion_rate <= 1.0:
            raise ValueError("Teacher completion gate must be in [0, 1].")
        if not 0.0 <= self.minimum_no_stop_plan_rate <= 1.0:
            raise ValueError("Teacher no-stop gate must be in [0, 1].")
        if (
            min(
                self.maximum_average_waiting_seconds,
                self.maximum_avoidable_icv_wait_seconds,
            )
            < 0.0
        ):
            raise ValueError("Teacher waiting-time gates must be non-negative.")


def evaluate_joint_teacher_episode(
    summary: Mapping[str, Any],
    gate: JointTeacherGateConfig,
) -> dict[str, Any]:
    surrogate = summary.get("surrogate_safety") or {}
    replay = summary.get("joint_replay_manifest") or {}
    hard_counters = summary.get("hard_counters") or {}
    checks = {
        "completed_episode": not bool(summary.get("training_terminated_early", True)),
        "no_supervision_failure": summary.get("supervision_failure") is None,
        "completion_rate": float(summary.get("completion_rate", 0.0))
        >= gate.minimum_completion_rate,
        "collision_free": int(summary.get("collision_count", 1)) == 0,
        "teleport_free": int(summary.get("teleport_count", 1)) == 0,
        "deadlock_free": int(summary.get("deadlock_count", 1)) == 0,
        "no_unauthorized_stopline_crossing": int(
            hard_counters.get("unauthorized_stopline_crossing_count", 1)
        )
        == 0,
        "no_control_attributed_emergency_braking": int(
            summary.get("control_attributed_emergency_braking_count", 1)
        )
        == 0,
        "no_critical_icv_encounter": int(
            surrogate.get(
                "icv_involved_teacher_gate_critical_encounter_count",
                surrogate.get("icv_involved_critical_encounter_count", 1),
            )
        )
        == 0,
        "geometry_safety_available": bool(
            surrogate.get("geometry_validation_available", False)
        ),
        "no_unnecessary_icv_wait": int(summary.get("unnecessary_wait_count", 1)) == 0,
        "no_icv_starvation": int(summary.get("icv_starvation_vehicle_count", 1)) == 0,
        "bounded_avoidable_icv_wait": float(
            summary.get("maximum_avoidable_icv_request_wait_seconds", float("inf"))
        )
        <= gate.maximum_avoidable_icv_wait_seconds,
        "bounded_average_wait": float(summary.get("average_waiting_time", float("inf")))
        <= gate.maximum_average_waiting_seconds,
        "no_stop_coordination_evidence": float(
            summary.get(
                "joint_continuous_coordination_rate",
                summary.get("joint_no_stop_plan_rate", 0.0),
            )
        )
        >= gate.minimum_no_stop_plan_rate,
        "no_joint_model_error": int(summary.get("joint_model_error_count", 1)) == 0,
        "no_joint_diffusion_error": int(summary.get("joint_diffusion_error_count", 1))
        == 0,
        "no_joint_vlm_error": int(summary.get("joint_vlm_error_count", 1)) == 0,
        "no_spawn_boundary_violation": int(
            summary.get("spawn_boundary_violation_count", 1)
        )
        == 0,
        "causal_joint_replay_present": (
            replay.get("schema_version") == JOINT_REPLAY_SCHEMA
            and replay.get("observation_schema") == JOINT_OBSERVATION_SCHEMA
            and replay.get("action_semantics") == JOINT_ACTION_SEMANTICS
            and replay.get("posterior_action_semantics")
            == JOINT_POSTERIOR_ACTION_SEMANTICS
            and int(replay.get("current_action_in_source_latent_count", -1)) == 0
            and int(replay.get("seed100_access_count", -1)) == 0
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "failed_checks": sorted(key for key, passed in checks.items() if not passed),
        "metrics": {
            "completion_rate": float(summary.get("completion_rate", 0.0)),
            "average_waiting_time": float(
                summary.get("average_waiting_time", float("inf"))
            ),
            "joint_no_stop_plan_rate": float(
                summary.get("joint_no_stop_plan_rate", 0.0)
            ),
            "joint_continuous_coordination_rate": float(
                summary.get(
                    "joint_continuous_coordination_rate",
                    summary.get("joint_no_stop_plan_rate", 0.0),
                )
            ),
            "maximum_avoidable_icv_request_wait_seconds": float(
                summary.get("maximum_avoidable_icv_request_wait_seconds", float("inf"))
            ),
            "collision_count": int(summary.get("collision_count", 0)),
            "critical_icv_encounter_count": int(
                surrogate.get("icv_involved_critical_encounter_count", 0)
            ),
            "teacher_gate_critical_icv_encounter_count": int(
                surrogate.get(
                    "icv_involved_teacher_gate_critical_encounter_count",
                    surrogate.get("icv_involved_critical_encounter_count", 0),
                )
            ),
        },
    }


def run_joint_teacher_acceptance(
    *,
    project_root: Path,
    base_config_path: Path,
    output_dir: Path,
    seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    gate: JointTeacherGateConfig | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    base_config_path = Path(base_config_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_values = tuple(int(seed) for seed in seeds)
    if seed_values != DEVELOPMENT_SEEDS:
        raise ValueError(
            "Joint teacher acceptance requires ordered seeds 7, 13, 21, 42."
        )
    gate = gate or JointTeacherGateConfig()
    base = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("Joint teacher base config must be a mapping.")

    episodes: list[dict[str, Any]] = []
    accepted_replays: list[tuple[Path, Path]] = []
    runner = RuleEpisodeRunner(project_root)
    for seed in seed_values:
        seed_dir = output_dir / f"seed_{seed}"
        sumo_dir = seed_dir / "sumo"
        raw = _seed_config(base, seed=seed, seed_dir=seed_dir, sumo_dir=sumo_dir)
        config_path = seed_dir / "joint_teacher_config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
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
            replay_manifest_path = sumo_dir / "roadside_joint_replay_manifest.json"
            if decision["passed"]:
                accepted_replays.append(
                    (
                        sumo_dir / "roadside_joint_replay_v1.npz",
                        replay_manifest_path,
                    )
                )
        except Exception as error:  # The report must survive a failed seed.
            summary = {}
            compact = {}
            decision = {
                "passed": False,
                "checks": {"episode_runtime_completed": False},
                "failed_checks": ["episode_runtime_completed"],
                "metrics": {},
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        episode = {
            "seed": seed,
            "split": "validation" if seed == VALIDATION_SEED else "train",
            "config_path": str(config_path),
            "output_dir": str(sumo_dir),
            "decision": decision,
            "summary": compact,
        }
        episodes.append(episode)
        (seed_dir / "teacher_gate.json").write_text(
            json.dumps(episode, indent=2, sort_keys=True), encoding="utf-8"
        )

    all_passed = len(accepted_replays) == len(DEVELOPMENT_SEEDS)
    corpus_manifest = None
    if all_passed:
        corpus_manifest = merge_joint_teacher_replays(
            accepted_replays,
            output_dir=output_dir / "corpus",
        )
    report = {
        "schema_version": JOINT_TEACHER_ACCEPTANCE_SCHEMA,
        "base_config_path": str(base_config_path),
        "gate": asdict(gate),
        "train_seeds": list(TRAIN_SEEDS),
        "validation_seed": VALIDATION_SEED,
        "seed100_access_count": 0,
        "episode_count": len(episodes),
        "accepted_episode_count": sum(
            int(episode["decision"]["passed"]) for episode in episodes
        ),
        "all_teacher_gates_passed": all_passed,
        "eligible_for_world_model_training": bool(
            all_passed and corpus_manifest is not None
        ),
        "episodes": episodes,
        "corpus_manifest": corpus_manifest,
    }
    (output_dir / "acceptance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def merge_joint_teacher_replays(
    replay_sources: Sequence[tuple[Path, Path]],
    *,
    output_dir: Path,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    validation_seed: int | None = VALIDATION_SEED,
) -> dict[str, Any]:
    expected_seed_values = tuple(int(seed) for seed in expected_seeds)
    train_seed_values = tuple(int(seed) for seed in train_seeds)
    if (
        not expected_seed_values
        or len(set(expected_seed_values)) != len(expected_seed_values)
        or not train_seed_values
        or not set(train_seed_values).issubset(expected_seed_values)
        or 100 in expected_seed_values
        or (
            validation_seed is not None
            and int(validation_seed) not in expected_seed_values
        )
    ):
        raise ValueError("Joint Replay corpus seed contract is invalid.")
    if len(replay_sources) != len(expected_seed_values):
        raise ValueError(
            "Joint Replay source count differs from the expected seed contract."
        )
    source_manifests: list[dict[str, Any]] = []
    source_arrays: list[dict[str, np.ndarray]] = []
    expected_keys: tuple[str, ...] | None = None
    contract: tuple[Any, ...] | None = None
    observed_seeds: list[int] = []
    for replay_path, manifest_path in replay_sources:
        replay_path = Path(replay_path).resolve()
        manifest_path = Path(manifest_path).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if _sha256(replay_path) != manifest.get("replay_sha256"):
            raise ValueError(f"Joint Replay hash mismatch: {replay_path}")
        current_contract = (
            manifest.get("schema_version"),
            manifest.get("observation_schema"),
            manifest.get("observation_dimension"),
            manifest.get("action_dimension"),
            manifest.get("maximum_icvs"),
            manifest.get("maximum_agents"),
            manifest.get("guidance_dimension"),
            manifest.get("action_key"),
            manifest.get("action_semantics"),
            manifest.get("posterior_action_semantics"),
        )
        if contract is None:
            contract = current_contract
        elif current_contract != contract:
            raise ValueError("Joint Replay source contracts differ.")
        if current_contract[0] != JOINT_REPLAY_SCHEMA:
            raise ValueError("Joint Replay source schema is incompatible.")
        if current_contract[1] != JOINT_OBSERVATION_SCHEMA:
            raise ValueError("Joint Replay observation schema is incompatible.")
        if current_contract[8] != JOINT_ACTION_SEMANTICS:
            raise ValueError("Joint Replay action semantics are incompatible.")
        if current_contract[9] != JOINT_POSTERIOR_ACTION_SEMANTICS:
            raise ValueError("Joint Replay posterior action semantics are non-causal.")
        with np.load(replay_path, allow_pickle=False) as source:
            arrays = {key: np.asarray(source[key]) for key in source.files}
        keys = tuple(sorted(arrays))
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise ValueError("Joint Replay source array fields differ.")
        count = len(arrays["reward"])
        if count <= 0 or any(len(value) != count for value in arrays.values()):
            raise ValueError("Joint Replay source arrays have inconsistent lengths.")
        seeds = np.unique(arrays["seed"])
        if len(seeds) != 1 or int(seeds[0]) != int(manifest.get("seed", -1)):
            raise ValueError("Joint Replay source seed boundary is invalid.")
        seed = int(seeds[0])
        if seed not in expected_seed_values or seed in observed_seeds:
            raise ValueError("Joint Replay source seed is duplicated or forbidden.")
        if np.count_nonzero(arrays["is_first"]) != 1:
            raise ValueError("Joint Replay source must contain exactly one episode.")
        observed_seeds.append(seed)
        source_manifests.append(manifest)
        source_arrays.append(arrays)
    if tuple(observed_seeds) != expected_seed_values:
        raise ValueError("Joint Replay sources do not match the ordered seed contract.")

    combined: dict[str, np.ndarray] = {}
    assert expected_keys is not None
    for key in expected_keys:
        parts: list[np.ndarray] = []
        for episode_id, arrays in enumerate(source_arrays):
            values = arrays[key].copy()
            if key == "episode_id":
                values[...] = episode_id
            parts.append(values)
        combined[key] = np.concatenate(parts, axis=0)
    _validate_combined_replay(combined, expected_seeds=expected_seed_values)

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_path = output_dir / "roadside_joint_replay_v1.npz"
    np.savez_compressed(replay_path, **combined)
    first = source_manifests[0]
    manifest = {
        key: first[key]
        for key in (
            "observation_dimension",
            "observation_schema",
            "action_dimension",
            "maximum_icvs",
            "maximum_agents",
            "agent_condition_dimension",
            "plan_embedding_dimension",
            "guidance_dimension",
            "reward_components",
            "action_key",
            "action_semantics",
            "posterior_action_semantics",
            "action_alignment",
        )
    }
    manifest.update(
        {
            "schema_version": JOINT_TEACHER_CORPUS_SCHEMA,
            "replay_path": str(replay_path),
            "replay_sha256": _sha256(replay_path),
            "transition_count": int(len(combined["reward"])),
            "episode_count": len(source_arrays),
            "episode_seeds": list(expected_seed_values),
            "train_seeds": list(train_seed_values),
            "validation_seed": (
                None if validation_seed is None else int(validation_seed)
            ),
            "seed100_access_count": 0,
            "current_action_in_source_latent_count": 0,
            "contains_stable_vehicle_ids": True,
            "contains_joint_plan_embedding": True,
            "contains_agent_plan_conditions": True,
            "contains_collision_pair_mask": True,
            "source_replays": [
                {
                    "seed": int(source["seed"]),
                    "scenario_id": source["scenario_id"],
                    "transition_count": int(source["transition_count"]),
                    "replay_sha256": source["replay_sha256"],
                }
                for source in source_manifests
            ],
        }
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _seed_config(
    base: Mapping[str, Any],
    *,
    seed: int,
    seed_dir: Path,
    sumo_dir: Path,
) -> dict[str, Any]:
    raw = deepcopy(dict(base))
    penetration_percent = int(round(float(raw.get("icv_penetration", 0.8)) * 100.0))
    if penetration_percent not in CURRICULUM_STAGE_BY_FIXED_PENETRATION:
        raise ValueError(
            "Joint teacher requires a registered fixed curriculum penetration."
        )
    raw["seed"] = int(seed)
    raw["run_type"] = "joint_teacher_multiseed_acceptance_v1"
    raw["cooldown_seconds"] = max(
        float(raw.get("cooldown_seconds", 0.0)),
        MINIMUM_ACCEPTANCE_COOLDOWN_SECONDS,
    )
    raw["paths"] = dict(raw["paths"])
    raw["paths"].update(
        {
            "route_file": str(seed_dir / "traffic.rou.xml"),
            "generation_summary": str(seed_dir / "traffic_generation_summary.json"),
            "output_dir": str(sumo_dir),
        }
    )
    rule = deepcopy(raw.get("rule_baseline", {}))
    overrides = deepcopy(rule.get("overrides", {}))
    coordination = deepcopy(overrides.get("coordination", {}))
    coordination.update(
        {
            "joint_replay_enabled": True,
            "joint_replay_scenario_id": (
                f"joint_teacher_p{penetration_percent:03d}_seed{seed}"
            ),
            "joint_diffusion_mode": "disabled",
        }
    )
    coordination.setdefault(
        "joint_curriculum_stage_id",
        CURRICULUM_STAGE_BY_FIXED_PENETRATION[penetration_percent],
    )
    overrides["coordination"] = coordination
    rule["overrides"] = overrides
    raw["rule_baseline"] = rule
    return raw


def _compact_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    surrogate = summary.get("surrogate_safety") or {}
    replay = summary.get("joint_replay_manifest") or {}
    keys = (
        "generated_vehicle_count",
        "arrived_vehicle_count",
        "actual_icv_penetration",
        "completion_rate",
        "average_waiting_time",
        "average_delay",
        "travel_time",
        "throughput_vph",
        "average_queue_length",
        "maximum_queue_length",
        "joint_no_stop_plan_rate",
        "joint_continuous_coordination_rate",
        "joint_required_stop_plan_rate",
        "maximum_avoidable_icv_request_wait_seconds",
        "unnecessary_wait_count",
        "icv_starvation_vehicle_count",
        "collision_count",
        "teleport_count",
        "deadlock_count",
        "control_attributed_emergency_braking_count",
        "joint_model_error_count",
        "joint_diffusion_error_count",
        "joint_vlm_error_count",
        "spawn_boundary_violation_count",
        "training_terminated_early",
    )
    result = {key: summary.get(key) for key in keys}
    result["surrogate_safety"] = {
        "geometry_validation_available": surrogate.get("geometry_validation_available"),
        "icv_involved_critical_encounter_count": surrogate.get(
            "icv_involved_critical_encounter_count"
        ),
        "icv_involved_control_relevant_critical_encounter_count": surrogate.get(
            "icv_involved_control_relevant_critical_encounter_count"
        ),
        "icv_involved_precontrol_critical_encounter_count": surrogate.get(
            "icv_involved_precontrol_critical_encounter_count"
        ),
        "icv_involved_unknown_relevance_critical_encounter_count": surrogate.get(
            "icv_involved_unknown_relevance_critical_encounter_count"
        ),
        "icv_involved_teacher_gate_critical_encounter_count": surrogate.get(
            "icv_involved_teacher_gate_critical_encounter_count"
        ),
        "minimum_ttc_seconds": surrogate.get("minimum_ttc_seconds"),
        "minimum_pet_seconds": surrogate.get("minimum_pet_seconds"),
        "maximum_drac_mps2": surrogate.get("maximum_drac_mps2"),
    }
    result["joint_replay"] = {
        "transition_count": replay.get("transition_count"),
        "replay_sha256": replay.get("replay_sha256"),
        "posterior_action_semantics": replay.get("posterior_action_semantics"),
    }
    return result


def _validate_combined_replay(
    arrays: Mapping[str, np.ndarray],
    *,
    expected_seeds: Sequence[int] = DEVELOPMENT_SEEDS,
) -> None:
    expected_seed_values = tuple(int(seed) for seed in expected_seeds)
    count = len(arrays["reward"])
    if count <= 0 or any(len(values) != count for values in arrays.values()):
        raise ValueError("Combined Joint Replay arrays have inconsistent lengths.")
    if np.any(arrays["seed"] == 100):
        raise RuntimeError("seed100 entered combined Joint Replay.")
    episodes = np.unique(arrays["episode_id"])
    if len(episodes) != len(expected_seed_values):
        raise ValueError("Combined Joint Replay episode count is invalid.")
    for episode_id, expected_seed in enumerate(expected_seed_values):
        indices = np.flatnonzero(arrays["episode_id"] == episode_id)
        if not len(indices) or np.any(np.diff(indices) != 1):
            raise ValueError("Combined Joint Replay episodes must be contiguous.")
        if np.count_nonzero(arrays["is_first"][indices]) != 1 or not bool(
            arrays["is_first"][indices[0]]
        ):
            raise ValueError("Combined Joint Replay first-step markers are invalid.")
        if (
            not bool(arrays["is_terminal"][indices[-1]])
            or float(arrays["continuation"][indices[-1]]) != 0.0
        ):
            raise ValueError("Combined Joint Replay terminal markers are invalid.")
        if np.any(arrays["seed"][indices] != expected_seed):
            raise ValueError("Combined Joint Replay seed split is invalid.")
    for values in arrays.values():
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise ValueError("Combined Joint Replay contains NaN or Inf.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
