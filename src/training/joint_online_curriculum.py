from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from src.agents.roadside.joint_observation import JOINT_OBSERVATION_SCHEMA
from src.agents.roadside.joint_replay import (
    JOINT_REPLAY_SCHEMA,
    JOINT_REWARD_SEMANTICS,
)
from src.baselines.rule_episode_runner import RuleEpisodeRunner
from src.control.joint_coordination import JOINT_CONTROL_SEMANTICS, JointIntentProvider
from src.control.joint_coordination_controller import JointCoordinationController
from src.control.joint_safe_exploration import (
    JointSafeExplorationConfig,
    SafeExplorationJointIntentProvider,
)
from src.env.sumo_env import SumoEnv
from src.evaluation.paired_penetration import summarize_episode_outputs
from src.rewards.rs_reward import JointRoadsideRewardConfig
from src.training.joint_counterfactual_credit import (
    apply_paired_counterfactual_credit,
)
from src.training.supervisor import SupervisorConfig, TrainingSupervisor
from src.traffic.joint_seed_contract import validate_audited_joint_seed


JOINT_ONLINE_CURRICULUM_SCHEMA = "joint_online_safe_dreamer_curriculum_v1"
JOINT_ONLINE_STATE_SCHEMA = "joint_online_safe_dreamer_state_v1"


@dataclass(frozen=True)
class JointOnlineStage:
    stage_id: int
    name: str
    target_vehicles_per_hour: float
    fixed_icv_penetration: float
    warmup_seconds: float
    simulation_seconds: float
    cooldown_seconds: float
    minimum_environment_episodes: int
    minimum_validation_pairs: int
    initial_exploration_probability: float
    minimum_exploration_probability: float
    exploration_decay: float
    maximum_arrival_delay_seconds: float
    minimum_completion_rate: float
    maximum_collision_rate: float
    maximum_deadlock_rate: float
    minimum_icv_wait_improvement_seconds: float
    minimum_icv_time_loss_improvement_seconds: float

    def __post_init__(self) -> None:
        if self.stage_id <= 0 or not self.name:
            raise ValueError("Joint online curriculum stage identity is invalid.")
        if (
            self.target_vehicles_per_hour <= 0.0
            or not 0.0 < self.fixed_icv_penetration <= 1.0
            or self.warmup_seconds < 0.0
            or self.simulation_seconds <= 0.0
            or self.cooldown_seconds < 0.0
        ):
            raise ValueError("Joint online curriculum demand is invalid.")
        if (
            min(
                self.minimum_environment_episodes,
                self.minimum_validation_pairs,
            )
            <= 0
        ):
            raise ValueError(
                "Joint online curriculum evidence counts must be positive."
            )
        probabilities = (
            self.initial_exploration_probability,
            self.minimum_exploration_probability,
            self.exploration_decay,
            self.minimum_completion_rate,
            self.maximum_collision_rate,
            self.maximum_deadlock_rate,
        )
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("Joint online curriculum rates must be in [0, 1].")
        if (
            self.minimum_exploration_probability > self.initial_exploration_probability
            or self.maximum_arrival_delay_seconds < 0.0
        ):
            raise ValueError("Joint online curriculum exploration bounds are invalid.")


@dataclass(frozen=True)
class JointOnlineCollectionConfig:
    episodes_per_seed_per_iteration: int
    control_zone_distance_m: float
    spawn_distance_to_stop_line_m: float
    deadlock_speed_threshold_mps: float
    deadlock_consecutive_steps: int
    maximum_icv_wait_seconds: float

    def __post_init__(self) -> None:
        if self.episodes_per_seed_per_iteration <= 0:
            raise ValueError("Online collection episode count must be positive.")
        if (
            self.control_zone_distance_m <= 0.0
            or self.spawn_distance_to_stop_line_m <= self.control_zone_distance_m
            or self.deadlock_speed_threshold_mps < 0.0
            or self.deadlock_consecutive_steps <= 0
            or self.maximum_icv_wait_seconds <= 0.0
        ):
            raise ValueError("Online collection safety envelope is invalid.")


@dataclass(frozen=True)
class JointOnlineOptimizationConfig:
    world_model_sequence_length: int
    world_model_batch_size: int
    world_model_updates_per_iteration: int
    actor_batch_size: int
    actor_updates_per_iteration: int
    actor_advantage_weighting: bool
    rollback_after_rejected_candidate: bool
    maximum_consecutive_rejections_before_retune: int
    maximum_paired_efficiency_regressions_for_development: int = 1

    def __post_init__(self) -> None:
        if (
            min(
                self.world_model_sequence_length,
                self.world_model_batch_size,
                self.world_model_updates_per_iteration,
                self.actor_batch_size,
                self.actor_updates_per_iteration,
                self.maximum_consecutive_rejections_before_retune,
            )
            <= 0
        ):
            raise ValueError("Online optimization dimensions must be positive.")
        if not self.actor_advantage_weighting:
            raise ValueError(
                "Teacher-free online training requires return-weighted Actor updates."
            )
        if self.maximum_paired_efficiency_regressions_for_development < 0:
            raise ValueError(
                "Development efficiency-regression allowance must be non-negative."
            )


@dataclass(frozen=True)
class JointOnlineCurriculum:
    base_traffic_config: Path
    train_seeds: tuple[int, ...]
    validation_seed: int
    paired_validation_seeds: tuple[int, ...]
    paired_anchor_seeds: tuple[int, ...]
    sealed_formal_gate_seed: int
    forbidden_seed: int
    collection: JointOnlineCollectionConfig
    optimization: JointOnlineOptimizationConfig
    stages: tuple[JointOnlineStage, ...]

    def stage(self, stage_id: int) -> JointOnlineStage:
        if not 1 <= int(stage_id) <= len(self.stages):
            raise ValueError(f"Unknown Joint online curriculum stage: {stage_id}")
        return self.stages[int(stage_id) - 1]


@dataclass(frozen=True)
class JointCandidateDecision:
    accepted: bool
    safe_for_further_training: bool
    score: float
    failed_checks: tuple[str, ...]
    metrics: Mapping[str, float]


@dataclass
class JointOnlineCurriculumState:
    current_stage_id: int = 1
    iteration: int = 0
    stage_environment_episode_count: int = 0
    stage_validation_pair_count: int = 0
    stage_smoke_episode_count: int = 0
    stage_smoke_validation_pair_count: int = 0
    registered_collection_iterations: list[int] = field(default_factory=list)
    exploration_probability: float = 1.0
    best_score: float | None = None
    best_world_model_checkpoint: str | None = None
    best_actor_checkpoint: str | None = None
    development_world_model_checkpoint: str | None = None
    development_actor_checkpoint: str | None = None
    replay_corpus_path: str | None = None
    replay_corpus_manifest_path: str | None = None
    safety_reward_multiplier: float = 1.0
    delay_reward_multiplier: float = 1.0
    consecutive_candidate_rejections: int = 0
    collection_contract_id: str | None = None
    collection_generation: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def initial(cls, curriculum: JointOnlineCurriculum) -> "JointOnlineCurriculumState":
        return cls(
            exploration_probability=(
                curriculum.stage(1).initial_exploration_probability
            )
        )

    def register_collection(self, report: Mapping[str, Any]) -> bool:
        if int(report.get("stage_id", -1)) != self.current_stage_id:
            raise ValueError("Collection report belongs to another curriculum stage.")
        iteration = int(report.get("iteration", -1))
        if iteration < 0:
            raise ValueError("Collection report has no valid iteration identity.")
        if iteration in self.registered_collection_iterations:
            return False
        self.stage_environment_episode_count += int(
            report.get(
                "replay_eligible_episode_count",
                report.get("episode_count", 0),
            )
        )
        self.registered_collection_iterations.append(iteration)
        self.registered_collection_iterations.sort()
        return True

    def reconcile_collections(self, reports: Sequence[Mapping[str, Any]]) -> None:
        """Rebuild the formal episode count from iteration-identified reports."""

        counts: dict[int, int] = {}
        for report in reports:
            if int(report.get("stage_id", -1)) != self.current_stage_id:
                continue
            iteration = int(report.get("iteration", -1))
            if iteration < 0:
                raise ValueError("Collection report has no valid iteration identity.")
            count = int(
                report.get(
                    "replay_eligible_episode_count",
                    report.get("episode_count", 0),
                )
            )
            if count < 0:
                raise ValueError("Collection episode count cannot be negative.")
            if iteration in counts and counts[iteration] != count:
                raise ValueError("Conflicting collection reports share one iteration.")
            counts[iteration] = count
        self.registered_collection_iterations = sorted(counts)
        self.stage_environment_episode_count = sum(counts.values())

    def register_candidate(
        self,
        *,
        curriculum: JointOnlineCurriculum,
        decision: JointCandidateDecision,
        world_model_checkpoint: Path,
        actor_checkpoint: Path,
    ) -> dict[str, Any]:
        stage = curriculum.stage(self.current_stage_id)
        score_noninferior = (
            self.best_score is None or decision.score + 1.0e-9 >= self.best_score
        )
        # Paired gates, not absolute scores from different demand seeds, decide
        # whether an online update can become the next incumbent.
        accepted = bool(decision.accepted)
        efficiency_regression_count = float(
            decision.metrics.get("paired_efficiency_regression_count", 0.0)
        )
        development_continuation = bool(
            not accepted
            and decision.safe_for_further_training
            and efficiency_regression_count
            <= curriculum.optimization.maximum_paired_efficiency_regressions_for_development
        )
        rollback = False
        if accepted:
            self.best_score = float(decision.score)
            self.best_world_model_checkpoint = str(
                Path(world_model_checkpoint).resolve()
            )
            self.best_actor_checkpoint = str(Path(actor_checkpoint).resolve())
            self.development_world_model_checkpoint = self.best_world_model_checkpoint
            self.development_actor_checkpoint = self.best_actor_checkpoint
            self.consecutive_candidate_rejections = 0
            self.exploration_probability = max(
                stage.minimum_exploration_probability,
                self.exploration_probability * stage.exploration_decay,
            )
        else:
            self.consecutive_candidate_rejections += 1
            rollback = bool(
                curriculum.optimization.rollback_after_rejected_candidate
                and self.best_world_model_checkpoint
                and self.best_actor_checkpoint
            )
            if not decision.safe_for_further_training:
                self.development_world_model_checkpoint = None
                self.development_actor_checkpoint = None
                self.exploration_probability = max(
                    stage.minimum_exploration_probability,
                    round(self.exploration_probability * 0.80, 10),
                )
                self.safety_reward_multiplier = min(
                    3.0, self.safety_reward_multiplier * 1.25
                )
            elif development_continuation:
                self.development_world_model_checkpoint = str(
                    Path(world_model_checkpoint).resolve()
                )
                self.development_actor_checkpoint = str(
                    Path(actor_checkpoint).resolve()
                )
            else:
                self.development_world_model_checkpoint = None
                self.development_actor_checkpoint = None
            efficiency_regression = efficiency_regression_count > 0.0
            if decision.safe_for_further_training or efficiency_regression:
                self.delay_reward_multiplier = min(
                    2.0, self.delay_reward_multiplier * 1.10
                )
        retune_required = bool(
            self.consecutive_candidate_rejections
            >= curriculum.optimization.maximum_consecutive_rejections_before_retune
        )
        event = {
            "iteration": self.iteration,
            "stage_id": self.current_stage_id,
            "candidate_accepted": accepted,
            "candidate_safe": decision.safe_for_further_training,
            "candidate_score": decision.score,
            "score_noninferior_to_previous_seed": score_noninferior,
            "failed_checks": list(decision.failed_checks),
            "rollback_to_best": rollback,
            "rollback_world_model_checkpoint": (
                self.best_world_model_checkpoint if rollback else None
            ),
            "rollback_actor_checkpoint": (
                self.best_actor_checkpoint if rollback else None
            ),
            "development_continuation": development_continuation,
            "development_rejection_reason": (
                "multiple_paired_efficiency_regressions"
                if not accepted
                and decision.safe_for_further_training
                and not development_continuation
                else None
            ),
            "development_world_model_checkpoint": (
                self.development_world_model_checkpoint
            ),
            "development_actor_checkpoint": self.development_actor_checkpoint,
            "exploration_probability": self.exploration_probability,
            "consecutive_candidate_rejections": (self.consecutive_candidate_rejections),
            "safety_reward_multiplier": self.safety_reward_multiplier,
            "delay_reward_multiplier": self.delay_reward_multiplier,
            "automatic_retune_required": retune_required,
            "exploration_adjustment": (
                "contract_after_unsafe_candidate"
                if not decision.safe_for_further_training
                else "hold_after_safe_rejection"
                if not accepted
                else "decay_after_accepted_candidate"
            ),
        }
        self.history.append(event)
        self.iteration += 1
        return event

    def apply_pending_retune(
        self, curriculum: JointOnlineCurriculum
    ) -> dict[str, Any] | None:
        """Apply a concrete exploration change after repeated rejections."""

        threshold = curriculum.optimization.maximum_consecutive_rejections_before_retune
        if self.consecutive_candidate_rejections < threshold:
            return None
        rejected_count = self.consecutive_candidate_rejections
        recent_rejections = [
            event
            for event in reversed(self.history)
            if event.get("candidate_accepted") is False
        ][:rejected_count]
        unsafe_rejection = any(
            event.get("candidate_safe") is False for event in recent_rejections
        )
        previous_probability = self.exploration_probability
        stage = curriculum.stage(self.current_stage_id)
        if unsafe_rejection:
            self.exploration_probability = max(
                stage.minimum_exploration_probability,
                round(self.exploration_probability * 0.80, 10),
            )
            event_type = "automatic_safety_exploration_contraction"
            adjustment = "contract_after_repeated_unsafe_candidates"
        else:
            self.exploration_probability = round(
                min(1.0, self.exploration_probability + 0.10), 10
            )
            event_type = "automatic_exploration_retune"
            adjustment = "expand_after_safe_efficiency_stagnation"
        self.consecutive_candidate_rejections = 0
        event = {
            "event_type": event_type,
            "iteration": self.iteration,
            "stage_id": self.current_stage_id,
            "trigger_rejection_count": rejected_count,
            "previous_exploration_probability": previous_probability,
            "exploration_probability": self.exploration_probability,
            "exploration_adjustment": adjustment,
            "arrival_time_exploration": (
                "full_model_to_kinematic_eta_advance_plus_bounded_delay"
            ),
        }
        self.history.append(event)
        return event

    def advance(self, curriculum: JointOnlineCurriculum) -> None:
        if self.current_stage_id >= len(curriculum.stages):
            raise ValueError("Final Joint online curriculum stage cannot advance.")
        self.current_stage_id += 1
        self.stage_environment_episode_count = 0
        self.stage_validation_pair_count = 0
        self.stage_smoke_episode_count = 0
        self.stage_smoke_validation_pair_count = 0
        self.registered_collection_iterations = []
        self.best_score = None
        self.development_world_model_checkpoint = None
        self.development_actor_checkpoint = None
        self.consecutive_candidate_rejections = 0
        self.safety_reward_multiplier = 1.0
        self.delay_reward_multiplier = 1.0
        self.exploration_probability = curriculum.stage(
            self.current_stage_id
        ).initial_exploration_probability

    def next_paired_validation_seed(self, curriculum: JointOnlineCurriculum) -> int:
        if not self.registered_collection_iterations:
            return int(curriculum.paired_validation_seeds[0])
        index = (len(self.registered_collection_iterations) - 1) % len(
            curriculum.paired_validation_seeds
        )
        return int(curriculum.paired_validation_seeds[index])
    def bind_collection_contract(
        self,
        *,
        curriculum: JointOnlineCurriculum,
        contract_id: str,
        reset_existing_evidence: bool,
    ) -> dict[str, Any] | None:
        """Bind one observation meaning to all replay and promotion evidence."""

        if not contract_id:
            raise ValueError("Joint online collection contract must be non-empty.")
        previous = self.collection_contract_id
        if previous == contract_id and not reset_existing_evidence:
            return None
        has_existing_evidence = bool(
            self.replay_corpus_path
            or self.replay_corpus_manifest_path
            or self.stage_environment_episode_count
            or self.stage_validation_pair_count
            or self.registered_collection_iterations
            or self.development_world_model_checkpoint
            or self.development_actor_checkpoint
        )
        reset = bool(
            has_existing_evidence
            and (reset_existing_evidence or previous not in (None, contract_id))
        )
        if reset:
            stage = curriculum.stage(self.current_stage_id)
            self.stage_environment_episode_count = 0
            self.stage_validation_pair_count = 0
            self.stage_smoke_episode_count = 0
            self.stage_smoke_validation_pair_count = 0
            self.registered_collection_iterations = []
            self.replay_corpus_path = None
            self.replay_corpus_manifest_path = None
            self.best_score = None
            self.development_world_model_checkpoint = None
            self.development_actor_checkpoint = None
            self.consecutive_candidate_rejections = 0
            self.safety_reward_multiplier = 1.0
            self.delay_reward_multiplier = 1.0
            self.exploration_probability = stage.initial_exploration_probability
            self.collection_generation += 1
        self.collection_contract_id = contract_id
        event = {
            "event_type": "collection_contract_binding",
            "iteration": self.iteration,
            "stage_id": self.current_stage_id,
            "previous_collection_contract_id": previous,
            "collection_contract_id": contract_id,
            "collection_generation": self.collection_generation,
            "evidence_reset": reset,
            "checkpoint_initialization_preserved": bool(
                self.best_world_model_checkpoint and self.best_actor_checkpoint
            ),
        }
        self.history.append(event)
        return event

    def save(self, path: Path) -> None:
        payload = {"schema_version": JOINT_ONLINE_STATE_SCHEMA, **asdict(self)}
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        temporary.replace(destination)

    @classmethod
    def restore(cls, path: Path) -> "JointOnlineCurriculumState":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.pop("schema_version", None) != JOINT_ONLINE_STATE_SCHEMA:
            raise ValueError("Joint online curriculum state schema is incompatible.")
        return cls(**payload)


def joint_online_paired_validation_suite_seeds(
    curriculum: JointOnlineCurriculum,
    *,
    primary_seed: int,
    smoke: bool = False,
) -> tuple[int, ...]:
    """Return the rotating seed plus fixed cross-seed deployment anchors."""

    primary = int(primary_seed)
    if primary not in curriculum.paired_validation_seeds:
        raise ValueError(
            f"Paired validation seed {primary} is outside the audited seed set."
        )
    if smoke:
        return (primary,)
    return tuple(dict.fromkeys((primary, *curriculum.paired_anchor_seeds)))


ModelProviderFactory = Callable[[Path, int], JointIntentProvider | None]


def joint_online_collection_contract_id(
    collection: JointOnlineCollectionConfig,
) -> str:
    return (
        f"{JOINT_OBSERVATION_SCHEMA}"
        f"|control={collection.control_zone_distance_m:.6f}"
        f"|position={collection.control_zone_distance_m:.6f}"
        f"|spawn={collection.spawn_distance_to_stop_line_m:.6f}"
        f"|reward={JOINT_REWARD_SEMANTICS}"
        f"|control_semantics={JOINT_CONTROL_SEMANTICS}"
    )


def joint_online_exploration_seed(
    *, stage_id: int, iteration: int, repeat: int, traffic_seed: int
) -> int:
    values = (stage_id, iteration, repeat, traffic_seed)
    if any(int(value) != value or value < 0 for value in values):
        raise ValueError("Joint online exploration seed coordinates are invalid.")
    return (
        int(stage_id) * 1_000_000_000
        + int(iteration) * 1_000_000
        + int(repeat) * 10_000
        + int(traffic_seed)
    )


def joint_online_route_generation_seed(
    *, stage_id: int, iteration: int, repeat: int, traffic_seed: int
) -> int:
    """Give every training episode distinct demand without changing its split seed."""

    value = joint_online_exploration_seed(
        stage_id=stage_id,
        iteration=iteration,
        repeat=repeat,
        traffic_seed=traffic_seed,
    )
    return int(value % (2**32))


def validate_joint_development_seed_selection(
    curriculum: JointOnlineCurriculum,
    *,
    seeds: Sequence[int],
    validation_seed: int,
) -> dict[str, Any]:
    """Reject training access to paired, sealed, or forbidden eval seeds."""

    selected = tuple(int(seed) for seed in seeds)
    validation = int(validation_seed)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Development collection seeds must be non-empty and unique.")
    if validation != curriculum.validation_seed or validation not in selected:
        raise ValueError("Development validation seed violates the curriculum contract.")
    training = tuple(seed for seed in selected if seed != validation)
    if not training:
        raise ValueError("Development collection requires at least one training seed.")
    undeclared = sorted(set(training) - set(curriculum.train_seeds))
    protected = {
        *curriculum.paired_validation_seeds,
        curriculum.sealed_formal_gate_seed,
        curriculum.forbidden_seed,
    }
    leaked = sorted(set(training) & protected)
    if undeclared or leaked:
        raise ValueError(
            "Development collection seed isolation failed: "
            f"undeclared_training={undeclared}, protected_training={leaked}."
        )
    return {
        "training_seeds": list(training),
        "validation_seed": validation,
        "paired_evaluation_seeds": list(curriculum.paired_validation_seeds),
        "sealed_formal_gate_seed": curriculum.sealed_formal_gate_seed,
        "forbidden_seed": curriculum.forbidden_seed,
        "protected_training_seed_access_count": 0,
    }


def load_joint_online_curriculum(
    path: Path, *, project_root: Path
) -> JointOnlineCurriculum:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != JOINT_ONLINE_CURRICULUM_SCHEMA
    ):
        raise ValueError("Joint online curriculum schema is incompatible.")
    stages = tuple(JointOnlineStage(**item) for item in raw.get("stages", ()))
    if tuple(stage.stage_id for stage in stages) != tuple(range(1, len(stages) + 1)):
        raise ValueError("Joint online curriculum stages must be contiguous.")
    if not stages:
        raise ValueError("Joint online curriculum has no stages.")
    penetrations = [stage.fixed_icv_penetration for stage in stages]
    if penetrations != sorted(penetrations):
        raise ValueError("Joint online curriculum penetration must be monotonic.")
    train_seeds = tuple(int(seed) for seed in raw["train_seeds"])
    validation_seed = int(raw["validation_seed"])
    paired_validation_seeds = tuple(
        int(seed) for seed in raw.get("paired_validation_seeds", (validation_seed,))
    )
    paired_anchor_seeds = tuple(
        int(seed) for seed in raw.get("paired_anchor_seeds", (validation_seed,))
    )
    sealed = int(raw["sealed_formal_gate_seed"])
    forbidden = int(raw["forbidden_seed"])
    if (
        len(set(train_seeds)) != len(train_seeds)
        or validation_seed in train_seeds
        or sealed in (*train_seeds, validation_seed)
        or forbidden in (*train_seeds, validation_seed)
        or not paired_validation_seeds
        or len(set(paired_validation_seeds)) != len(paired_validation_seeds)
        or not paired_anchor_seeds
        or len(set(paired_anchor_seeds)) != len(paired_anchor_seeds)
        or not set(paired_anchor_seeds) <= set(paired_validation_seeds)
        or set(paired_validation_seeds) & set(train_seeds)
        or sealed in paired_validation_seeds
        or forbidden in paired_validation_seeds
        or validation_seed not in paired_validation_seeds
        or validation_seed not in paired_anchor_seeds
    ):
        raise ValueError("Joint online curriculum seed isolation is invalid.")
    for seed in paired_validation_seeds:
        validate_audited_joint_seed(seed)
    base = Path(raw["base_traffic_config"])
    if not base.is_absolute():
        base = Path(project_root).resolve() / base
    if not base.is_file():
        raise FileNotFoundError(base)
    return JointOnlineCurriculum(
        base_traffic_config=base,
        train_seeds=train_seeds,
        validation_seed=validation_seed,
        paired_validation_seeds=paired_validation_seeds,
        paired_anchor_seeds=paired_anchor_seeds,
        sealed_formal_gate_seed=sealed,
        forbidden_seed=forbidden,
        collection=JointOnlineCollectionConfig(**raw["collection"]),
        optimization=JointOnlineOptimizationConfig(**raw["optimization"]),
        stages=stages,
    )


def build_joint_online_episode_config(
    *,
    base: Mapping[str, Any],
    stage: JointOnlineStage,
    collection: JointOnlineCollectionConfig,
    seed: int,
    episode_dir: Path,
    iteration: int,
    repeat: int = 0,
    safety_reward_multiplier: float = 1.0,
    delay_reward_multiplier: float = 1.0,
) -> dict[str, Any]:
    raw = deepcopy(dict(base))
    raw.update(
        {
            "run_type": "joint_online_safe_dreamer_environment_collection",
            "seed": int(seed),
            "traffic_level": f"online_stage_{stage.stage_id}",
            "target_vehicles_per_hour": stage.target_vehicles_per_hour,
            "icv_penetration": stage.fixed_icv_penetration,
            "warmup_seconds": stage.warmup_seconds,
            "simulation_seconds": stage.simulation_seconds,
            "cooldown_seconds": stage.cooldown_seconds,
        }
    )
    raw["traffic"] = {
        **dict(raw.get("traffic", {})),
        "penetration_assignment": "exact",
    }
    raw["route_generation"] = {
        **dict(raw.get("route_generation", {})),
        "extend_routes_upstream": True,
        "spawn_distance_to_stop_line": collection.spawn_distance_to_stop_line_m,
        "random_seed": joint_online_route_generation_seed(
            stage_id=stage.stage_id,
            iteration=iteration,
            repeat=repeat,
            traffic_seed=seed,
        ),
    }
    raw["surrogate_safety"] = {
        **dict(raw.get("surrogate_safety", {})),
        "enabled": True,
        "range_m": collection.control_zone_distance_m,
    }
    episode = Path(episode_dir).resolve()
    raw["paths"] = {
        **dict(raw["paths"]),
        "route_file": str(episode / "traffic.rou.xml"),
        "generation_summary": str(episode / "traffic_generation_summary.json"),
        "output_dir": str(episode / "sumo"),
    }
    rule = deepcopy(raw.get("rule_baseline", {}))
    overrides = deepcopy(rule.get("overrides", {}))
    coordination = deepcopy(overrides.get("coordination", {}))
    coordination.update(
        {
            "joint_replay_enabled": True,
            "joint_curriculum_stage_id": stage.stage_id,
            "joint_replay_scenario_id": (
                f"joint_online_stage{stage.stage_id}_iteration{iteration}_"
                f"seed{seed}_repeat{repeat:02d}"
            ),
            "joint_diffusion_mode": "disabled",
            "joint_reward_safety_multiplier": safety_reward_multiplier,
            "joint_reward_delay_multiplier": delay_reward_multiplier,
        }
    )
    request = deepcopy(overrides.get("request", {}))
    request["control_zone_distance"] = collection.control_zone_distance_m
    integration = deepcopy(overrides.get("integration", {}))
    integration.update(
        {
            "hdv_execution_mode": "sumo_native",
            "ungranted_icv_sumo_native": True,
            "hdv_priority_detection_distance": collection.control_zone_distance_m,
            "hdv_hard_safety_preview_distance_m": (
                collection.control_zone_distance_m
            ),
        }
    )
    overrides.update(
        {
            "coordination": coordination,
            "request": request,
            "integration": integration,
        }
    )
    rule["overrides"] = overrides
    raw["rule_baseline"] = rule
    return raw


def collect_joint_online_iteration(
    *,
    project_root: Path,
    curriculum: JointOnlineCurriculum,
    stage: JointOnlineStage,
    output_dir: Path,
    iteration: int,
    exploration_probability: float,
    model_provider_factory: ModelProviderFactory | None = None,
    seeds: Sequence[int] | None = None,
    safety_reward_multiplier: float = 1.0,
    delay_reward_multiplier: float = 1.0,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    base = yaml.safe_load(curriculum.base_traffic_config.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("Joint online base traffic config must be a mapping.")
    seed_values = tuple(
        int(seed)
        for seed in (
            seeds
            if seeds is not None
            else (*curriculum.train_seeds, curriculum.validation_seed)
        )
    )
    validate_joint_development_seed_selection(
        curriculum,
        seeds=seed_values,
        validation_seed=curriculum.validation_seed,
    )
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runner = RuleEpisodeRunner(root)
    episodes: list[dict[str, Any]] = []
    replay_sources: list[tuple[Path, Path]] = []

    for repeat in range(curriculum.collection.episodes_per_seed_per_iteration):
        for seed in seed_values:
            split = "validation" if seed == curriculum.validation_seed else "train"
            episode_dir = (
                output
                / f"iteration_{iteration:04d}"
                / (f"{split}_seed_{seed}_repeat_{repeat:02d}")
            )
            raw = build_joint_online_episode_config(
                base=base,
                stage=stage,
                collection=curriculum.collection,
                seed=seed,
                episode_dir=episode_dir,
                iteration=iteration,
                repeat=repeat,
                safety_reward_multiplier=safety_reward_multiplier,
                delay_reward_multiplier=delay_reward_multiplier,
            )
            config_path = episode_dir / "config.yaml"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(
                yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            model_provider = (
                model_provider_factory(config_path, seed)
                if model_provider_factory is not None
                else None
            )
            provider = SafeExplorationJointIntentProvider(
                JointSafeExplorationConfig(
                    seed=joint_online_exploration_seed(
                        stage_id=stage.stage_id,
                        iteration=iteration,
                        repeat=repeat,
                        traffic_seed=seed,
                    ),
                    exploration_probability=exploration_probability,
                    maximum_arrival_delay_seconds=(stage.maximum_arrival_delay_seconds),
                ),
                model_provider=model_provider,
            )

            def controller_factory(**kwargs: Any) -> JointCoordinationController:
                return JointCoordinationController(
                    **kwargs, joint_intent_provider=provider
                )

            supervisor = TrainingSupervisor(
                episode_dir / "supervision",
                SupervisorConfig(
                    deadlock_speed_threshold=(
                        curriculum.collection.deadlock_speed_threshold_mps
                    ),
                    deadlock_consecutive_steps=(
                        curriculum.collection.deadlock_consecutive_steps
                    ),
                    maximum_icv_wait_seconds=(
                        curriculum.collection.maximum_icv_wait_seconds
                    ),
                    unnecessary_wait_consecutive_steps=25,
                    authorized_stop_consecutive_steps=25,
                    # Exact-route online collection must distinguish a legal
                    # saturated wait from an avoidable continuously clear gap.
                    enforce_absolute_icv_wait_gate=False,
                    # Every online episode now owns an exact-route native
                    # reference. Direct ICV encounters still receive Replay
                    # penalties, while candidate safety is decided by the
                    # paired noninferiority result instead of an absolute SSM
                    # count that may already exist in native SUMO.
                    enforce_absolute_sumo_emergency_braking_gate=False,
                    enforce_absolute_icv_surrogate_gate=False,
                ),
            )
            try:
                summary = runner.run(
                    config_path,
                    controller_factory=controller_factory,
                    supervisor=supervisor,
                )
                replay_path = episode_dir / "sumo" / "roadside_joint_replay_v1.npz"
                replay_manifest_path = (
                    episode_dir / "sumo" / "roadside_joint_replay_manifest.json"
                )
                counterfactual_credit = _apply_online_counterfactual_credit(
                    project_root=root,
                    episode_dir=episode_dir,
                    controlled_raw=raw,
                    replay_path=replay_path,
                    replay_manifest_path=replay_manifest_path,
                    stage_id=stage.stage_id,
                )
                summary["paired_counterfactual_safety_regression_count"] = int(
                    counterfactual_credit["positive_critical_encounter_delta"] > 0
                )
                summary["paired_counterfactual_safety_noninferior"] = bool(
                    counterfactual_credit["positive_critical_encounter_delta"] == 0
                    and counterfactual_credit[
                        "background_externality_unattributed_count"
                    ]
                    == 0
                )
                updated_replay_manifest = json.loads(
                    replay_manifest_path.read_text(encoding="utf-8")
                )
                summary["joint_replay_manifest"] = updated_replay_manifest
                (episode_dir / "sumo" / "episode_summary.json").write_text(
                    json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
                )
                compact = _compact_online_summary(summary)
                replay_eligible, replay_failures = _replay_eligibility(summary)
                if replay_eligible:
                    replay_sources.append((replay_path, replay_manifest_path))
                episode = {
                    "seed": seed,
                    "route_generation_seed": raw["route_generation"]["random_seed"],
                    "split": split,
                    "repeat": repeat,
                    "config_path": str(config_path),
                    "output_dir": str(episode_dir / "sumo"),
                    "replay_path": str(replay_path),
                    "replay_manifest_path": str(replay_manifest_path),
                    "replay_eligible": replay_eligible,
                    "replay_failed_checks": replay_failures,
                    "counterfactual_credit": counterfactual_credit,
                    "summary": compact,
                }
            except Exception as error:
                episode = {
                    "seed": seed,
                    "split": split,
                    "repeat": repeat,
                    "config_path": str(config_path),
                    "output_dir": str(episode_dir / "sumo"),
                    "replay_eligible": False,
                    "replay_failed_checks": ["episode_runtime_completed"],
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "summary": {},
                }
            episodes.append(episode)
            (episode_dir / "collection_result.json").write_text(
                json.dumps(episode, indent=2, sort_keys=True), encoding="utf-8"
            )

    report = {
        "schema_version": JOINT_ONLINE_CURRICULUM_SCHEMA,
        "stage_id": stage.stage_id,
        "stage_name": stage.name,
        "iteration": iteration,
        "teacher_policy_required": False,
        "exploration_probability": exploration_probability,
        "episode_count": len(episodes),
        "replay_eligible_episode_count": len(replay_sources),
        "failed_episode_replays_retained_when_causal": True,
        "train_seeds": list(curriculum.train_seeds),
        "validation_seed": curriculum.validation_seed,
        "seed73_access_count": 0,
        "seed100_access_count": 0,
        "episodes": episodes,
        "replay_sources": [
            [str(replay), str(manifest)] for replay, manifest in replay_sources
        ],
    }
    report_path = output / f"iteration_{iteration:04d}" / "collection_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def evaluate_joint_candidate(
    summaries: Sequence[Mapping[str, Any]],
    *,
    paired_comparisons: Sequence[Mapping[str, Any]] = (),
    expected_episode_count: int | None = None,
) -> JointCandidateDecision:
    expected_count = (
        len(summaries)
        if expected_episode_count is None
        else int(expected_episode_count)
    )
    if expected_count <= 0:
        raise ValueError("Candidate validation must expect at least one episode.")
    if not summaries:
        return JointCandidateDecision(
            False,
            False,
            -1.0e9,
            ("validation_episode_count_complete",),
            {
                "episode_count": 0.0,
                "expected_episode_count": float(expected_count),
                "missing_episode_count": float(expected_count),
            },
        )
    count = len(summaries)
    validation_episode_count_complete = count == expected_count
    collisions = sum(int(item.get("collision_count", 0)) for item in summaries)
    deadlocks = sum(int(item.get("deadlock_count", 0)) for item in summaries)
    early = sum(
        bool(item.get("training_terminated_early", False)) for item in summaries
    )
    safety_early = sum(
        _is_safety_supervision_failure(item.get("supervision_failure"))
        for item in summaries
    )
    counterfactual_safety_regressions = sum(
        int(item.get("paired_counterfactual_safety_regression_count", 0))
        for item in summaries
    )
    model_errors = sum(
        int(item.get("joint_model_error_count", 0)) for item in summaries
    )
    teacher_actions = sum(
        int((item.get("joint_policy_audit") or {}).get("teacher_action_count", 0))
        for item in summaries
    )
    model_calls = sum(
        int(
            ((item.get("joint_policy_audit") or {}).get("model_provider") or {}).get(
                "actor_call_count", 0
            )
        )
        for item in summaries
    )
    planned_vehicle_steps = sum(
        int(item.get("joint_planned_vehicle_steps", 0)) for item in summaries
    )
    completion_rate = (
        sum(float(item.get("completion_rate", 0.0)) for item in summaries) / count
    )
    mean_wait = (
        sum(float(item.get("average_waiting_time", 0.0)) for item in summaries) / count
    )
    wait_improvements = [
        value
        for comparison in paired_comparisons
        if (value := _paired_icv_wait_improvement(comparison)) is not None
    ]
    mean_wait_improvement = (
        sum(wait_improvements) / len(wait_improvements) if wait_improvements else 0.0
    )
    time_loss_improvements = [
        value
        for comparison in paired_comparisons
        if (value := _paired_icv_time_loss_improvement(comparison)) is not None
    ]
    mean_time_loss_improvement = (
        sum(time_loss_improvements) / len(time_loss_improvements)
        if time_loss_improvements
        else 0.0
    )
    paired_no_regression = all(
        bool(comparison.get("no_regression_passed", True))
        for comparison in paired_comparisons
    )
    paired_evidence_eligible = all(
        bool(comparison.get("eligible_for_aggregate", True))
        for comparison in paired_comparisons
    )
    paired_safety_regressions = sum(
        _paired_has_safety_regression(comparison)
        for comparison in paired_comparisons
    )
    paired_efficiency_regressions = sum(
        _paired_has_efficiency_regression(comparison)
        for comparison in paired_comparisons
    )
    checks = {
        "collision_free": collisions == 0,
        "deadlock_free": deadlocks == 0,
        "no_early_termination": early == 0,
        "no_model_error": model_errors == 0,
        "teacher_free": teacher_actions == 0,
        "dreamer_actor_executed": model_calls > 0 and planned_vehicle_steps > 0,
        "minimum_development_completion": completion_rate >= 0.80,
        "validation_episode_count_complete": validation_episode_count_complete,
        "counterfactual_safety_noninferior": (
            counterfactual_safety_regressions == 0
        ),
        "paired_evidence_eligible": paired_evidence_eligible,
        "paired_no_regression": paired_no_regression,
    }
    safe = all(
        checks[key]
        for key in (
            "collision_free",
            "deadlock_free",
            "no_model_error",
            "teacher_free",
        )
    ) and safety_early == 0 and paired_safety_regressions == 0
    safe = bool(
        safe
        and counterfactual_safety_regressions == 0
        and paired_evidence_eligible
        and validation_episode_count_complete
    )
    accepted = all(checks.values())
    score = (
        10.0 * completion_rate
        - mean_wait
        + mean_wait_improvement
        + mean_time_loss_improvement
        - 100.0 * collisions
        - 20.0 * deadlocks
        - 10.0 * early
        - 10.0 * model_errors
    )
    metrics = {
        "episode_count": float(count),
        "expected_episode_count": float(expected_count),
        "missing_episode_count": float(max(0, expected_count - count)),
        "completion_rate": completion_rate,
        "average_waiting_time": mean_wait,
        "mean_icv_wait_improvement_seconds": mean_wait_improvement,
        "mean_icv_time_loss_improvement_seconds": mean_time_loss_improvement,
        "collision_count": float(collisions),
        "deadlock_count": float(deadlocks),
        "early_termination_count": float(early),
        "safety_early_termination_count": float(safety_early),
        "paired_safety_regression_count": float(paired_safety_regressions),
        "counterfactual_safety_regression_count": float(
            counterfactual_safety_regressions
        ),
        "paired_efficiency_regression_count": float(
            paired_efficiency_regressions
        ),
        "paired_ineligible_evidence_count": float(
            sum(
                not bool(comparison.get("eligible_for_aggregate", True))
                for comparison in paired_comparisons
            )
        ),
        "joint_model_error_count": float(model_errors),
        "teacher_action_count": float(teacher_actions),
        "dreamer_actor_call_count": float(model_calls),
        "dreamer_planned_vehicle_step_count": float(planned_vehicle_steps),
    }
    return JointCandidateDecision(
        accepted=accepted,
        safe_for_further_training=safe,
        score=float(score),
        failed_checks=tuple(sorted(key for key, value in checks.items() if not value)),
        metrics=metrics,
    )


_SAFETY_SUPERVISION_FAILURE_CODES = frozenset(
    {
        "collision_rate_nonzero",
        "deadlock",
        "deadlock_rate_high",
        "reservation_slot_safety_denial",
        "sumo_emergency_braking",
        "surrogate_safety_critical_icv_conflict",
        "surrogate_safety_evidence_missing",
    }
)

_PAIRED_SAFETY_GATES = frozenset(
    {
        "collision_noninferiority",
        "critical_conflict_noninferiority",
        "emergency_braking_noninferiority",
        "teleport_noninferiority",
        "trajectory_emergency_deceleration_noninferiority",
    }
)

_PAIRED_EFFICIENCY_GATES = frozenset(
    {
        "completion_noninferiority",
        "hdv_externality_limit",
        "icv_individual_regression_limit",
        "icv_individual_time_loss_regression_limit",
        "icv_mean_time_loss_noninferiority",
        "icv_mean_wait_noninferiority",
        "icv_tail_time_loss_noninferiority",
        "icv_tail_wait_noninferiority",
    }
)


def _is_safety_supervision_failure(failure: Any) -> bool:
    return bool(
        isinstance(failure, Mapping)
        and str(failure.get("code", "")) in _SAFETY_SUPERVISION_FAILURE_CODES
    )


def _paired_has_safety_regression(comparison: Mapping[str, Any]) -> bool:
    if comparison.get("paired_supervision_failure_code") == "paired_safety_regression":
        return True
    gates = comparison.get("supervision_gates")
    return bool(
        isinstance(gates, Mapping)
        and any(gates.get(gate) is False for gate in _PAIRED_SAFETY_GATES)
    )


def _paired_has_efficiency_regression(comparison: Mapping[str, Any]) -> bool:
    gates = comparison.get("supervision_gates")
    if isinstance(gates, Mapping):
        return any(gates.get(gate) is False for gate in _PAIRED_EFFICIENCY_GATES)
    return bool(
        comparison.get("no_regression_passed") is False
        and not _paired_has_safety_regression(comparison)
    )


def evaluate_joint_stage_promotion(
    *,
    state: JointOnlineCurriculumState,
    stage: JointOnlineStage,
    candidate: JointCandidateDecision,
    validation_pair_count: int,
) -> dict[str, Any]:
    metrics = candidate.metrics
    episode_count = max(float(metrics.get("episode_count", 1.0)), 1.0)
    collision_rate = float(metrics.get("collision_count", 0.0)) / episode_count
    deadlock_rate = float(metrics.get("deadlock_count", 0.0)) / episode_count
    checks = {
        "minimum_environment_episodes": (
            state.stage_environment_episode_count >= stage.minimum_environment_episodes
        ),
        "minimum_validation_pairs": (
            validation_pair_count >= stage.minimum_validation_pairs
        ),
        "candidate_accepted": candidate.accepted,
        "minimum_completion_rate": float(metrics.get("completion_rate", 0.0))
        >= stage.minimum_completion_rate,
        "maximum_collision_rate": collision_rate <= stage.maximum_collision_rate,
        "maximum_deadlock_rate": deadlock_rate <= stage.maximum_deadlock_rate,
        "minimum_icv_wait_improvement_seconds": float(
            metrics.get("mean_icv_wait_improvement_seconds", -math.inf)
        )
        >= stage.minimum_icv_wait_improvement_seconds,
        "minimum_icv_time_loss_improvement_seconds": float(
            metrics.get("mean_icv_time_loss_improvement_seconds", -math.inf)
        )
        >= stage.minimum_icv_time_loss_improvement_seconds,
    }
    return {
        "stage_id": stage.stage_id,
        "passed": all(checks.values()),
        "checks": checks,
        "failed_checks": sorted(key for key, value in checks.items() if not value),
        "environment_episode_count": state.stage_environment_episode_count,
        "validation_pair_count": validation_pair_count,
        "metrics": dict(metrics),
    }


def _apply_online_counterfactual_credit(
    *,
    project_root: Path,
    episode_dir: Path,
    controlled_raw: Mapping[str, Any],
    replay_path: Path,
    replay_manifest_path: Path,
    stage_id: int,
) -> dict[str, Any]:
    """Run native SUMO on the frozen route and align Replay with paired gates."""

    if not replay_path.is_file() or not replay_manifest_path.is_file():
        raise FileNotFoundError("Controlled episode did not produce a causal Replay.")
    native_dir = episode_dir / "native_counterfactual"
    native_raw = deepcopy(dict(controlled_raw))
    native_raw["run_type"] = "joint_online_native_counterfactual_reference"
    native_raw["paths"] = {
        **dict(native_raw["paths"]),
        "output_dir": str(native_dir.resolve()),
    }
    native_config_path = episode_dir / "native_counterfactual_config.yaml"
    native_config_path.write_text(
        yaml.safe_dump(native_raw, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    native_env = SumoEnv(project_root)
    try:
        native_env.reset(native_config_path)
        while not native_env.done:
            native_env.step()
    finally:
        native_env.close()

    controlled_dir = episode_dir / "sumo"
    controlled_metrics = summarize_episode_outputs(
        controlled_dir, raw_config=controlled_raw
    )
    native_metrics = summarize_episode_outputs(native_dir, raw_config=native_raw)
    evidence_dir = episode_dir / "counterfactual_credit"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    controlled_metrics_path = evidence_dir / "controlled_metrics.json"
    native_metrics_path = evidence_dir / "native_metrics.json"
    controlled_metrics_path.write_text(
        json.dumps(controlled_metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    native_metrics_path.write_text(
        json.dumps(native_metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    credit = apply_paired_counterfactual_credit(
        replay_path=replay_path,
        replay_manifest_path=replay_manifest_path,
        controlled_episode_summary_path=controlled_metrics_path,
        native_episode_summary_path=native_metrics_path,
        controlled_vehicle_summary_path=controlled_dir / "vehicle_summary.csv",
        native_vehicle_summary_path=native_dir / "vehicle_summary.csv",
        measurement_begin_seconds=float(controlled_raw["warmup_seconds"]),
        measurement_end_seconds=float(controlled_raw["warmup_seconds"])
        + float(controlled_raw["simulation_seconds"]),
        reward_config=JointRoadsideRewardConfig.for_curriculum_stage(stage_id),
    )
    credit["native_config_path"] = str(native_config_path)
    credit["controlled_metrics_path"] = str(controlled_metrics_path)
    credit["native_metrics_path"] = str(native_metrics_path)
    (evidence_dir / "credit_report.json").write_text(
        json.dumps(credit, indent=2, sort_keys=True), encoding="utf-8"
    )
    return credit


def _replay_eligibility(summary: Mapping[str, Any]) -> tuple[bool, list[str]]:
    replay = summary.get("joint_replay_manifest") or {}
    audit = summary.get("joint_policy_audit") or {}
    checks = {
        "causal_replay": replay.get("schema_version") == JOINT_REPLAY_SCHEMA,
        "nonempty_replay": int(replay.get("transition_count", 0)) > 0,
        "no_current_action_leakage": int(
            replay.get("current_action_in_source_latent_count", -1)
        )
        == 0,
        "teacher_free": int(audit.get("teacher_action_count", -1)) == 0,
        "seed100_untouched": int(replay.get("seed100_access_count", -1)) == 0,
        "paired_counterfactual_credit": bool(
            replay.get("paired_counterfactual_credit_applied", False)
        ),
    }
    failures = sorted(key for key, value in checks.items() if not value)
    return not failures, failures


def _compact_online_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "generated_vehicle_count",
        "arrived_vehicle_count",
        "actual_icv_penetration",
        "completion_rate",
        "average_waiting_time",
        "average_delay",
        "throughput_vph",
        "joint_no_stop_plan_rate",
        "joint_continuous_coordination_rate",
        "joint_planned_vehicle_steps",
        "maximum_avoidable_icv_request_wait_seconds",
        "unnecessary_wait_count",
        "icv_starvation_vehicle_count",
        "collision_count",
        "teleport_count",
        "deadlock_count",
        "control_attributed_emergency_braking_count",
        "joint_model_error_count",
        "training_terminated_early",
        "supervision_failure",
        "joint_policy_audit",
        "joint_replay_manifest",
        "paired_counterfactual_safety_regression_count",
        "paired_counterfactual_safety_noninferior",
    )
    return {key: summary.get(key) for key in keys}


def _paired_icv_wait_improvement(
    comparison: Mapping[str, Any],
) -> float | None:
    direct = comparison.get("mean_icv_wait_improvement_seconds")
    if direct is not None:
        return float(direct)
    delta = (
        comparison.get("icv_delta")
        or (comparison.get("paired_delta") or {}).get("icv")
        or comparison.get("icv")
        or {}
    )
    if "mean_waiting_time_delta_seconds" in delta:
        return -float(delta["mean_waiting_time_delta_seconds"])
    return None


def _paired_icv_time_loss_improvement(
    comparison: Mapping[str, Any],
) -> float | None:
    direct = comparison.get("mean_icv_time_loss_improvement_seconds")
    if direct is not None:
        return float(direct)
    delta = (
        comparison.get("icv_delta")
        or (comparison.get("paired_delta") or {}).get("icv")
        or comparison.get("icv")
        or {}
    )
    if "mean_time_loss_delta_seconds" in delta:
        return -float(delta["mean_time_loss_delta_seconds"])
    return None
