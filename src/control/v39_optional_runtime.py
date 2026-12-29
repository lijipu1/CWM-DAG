"""Optional v39 System-2 and Diffusion shadow providers.

The providers in this module are deliberately read-only. They enrich the v39
observation and audit stream, while EFSS/ST-Graph/SUMO remain the authority for
all actuation and hard safety decisions.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
import json

import numpy as np

from src.env.bev_renderer import BEVBounds, BEVRenderer
from src.models.diffusion_jax import JAXNoisePredictor
from src.models.diffusion_wm import (
    CurrentTrafficSceneProvider,
    DiffusionConditionGuard,
    DiffusionConfig,
    DiffusionPhaseRiskBackend,
    ProbabilityCalibrator,
)
from src.models.vlm_planner import (
    EpisodeVLMGuidanceCoordinator,
    StructuredVLMPlanner,
    build_vlm_provider,
)


class V39PhaseDiffusionShadowProvider:
    """Adapt the approved phase-conditioned Diffusion model to v39 observations."""

    def __init__(
        self,
        *,
        backend: DiffusionPhaseRiskBackend,
        scene_provider: CurrentTrafficSceneProvider,
        policy_backend: Any,
        phase_records: Mapping[str, Mapping[str, Any]],
        phase_ids: Sequence[str],
        # Direct construction is kept backwards-compatible for small unit
        # tests. Production builders always resolve and verify the source
        # latent manifest before setting this value.
        lineage_status: str = "matched",
        expected_world_model_checkpoint_sha256: str | None = None,
        active_world_model_checkpoint_sha256: str | None = None,
    ) -> None:
        self.backend = backend
        self.scene_provider = scene_provider
        self.policy_backend = policy_backend
        self.phase_records = dict(phase_records)
        self.phase_ids = tuple(str(value) for value in phase_ids)
        self.lineage_status = str(lineage_status)
        self.expected_world_model_checkpoint_sha256 = (
            str(expected_world_model_checkpoint_sha256)
            if expected_world_model_checkpoint_sha256
            else None
        )
        self.active_world_model_checkpoint_sha256 = (
            str(active_world_model_checkpoint_sha256)
            if active_world_model_checkpoint_sha256
            else None
        )
        self.last_states: tuple[Any, ...] = ()
        self.call_count = 0
        self.no_latent_count = 0
        self.error_count = 0
        self.lineage_block_count = 0

    def update(self, states: Sequence[Any]) -> None:
        self.last_states = tuple(states)
        self.scene_provider.update(self.last_states)

    def predict(self, *, simulation_time: float, scene: Any) -> Mapping[str, Any]:
        del scene
        self.call_count += 1
        if self.lineage_status != "matched":
            self.lineage_block_count += 1
            return {
                "status": f"lineage_{self.lineage_status}",
                "valid_prediction": False,
                "predicted_collision_probability": 1.0,
                "maximum_collision_probability": 1.0,
                "vehicle_probabilities": {},
                "phase_id": "phase_clearance",
                "control_approved": False,
            }
        latent = getattr(self.policy_backend, "latest_latent", None)
        if latent is None:
            self.no_latent_count += 1
            return {
                "status": "no_causal_latent",
                "valid_prediction": False,
                "predicted_collision_probability": 1.0,
                "maximum_collision_probability": 1.0,
                "vehicle_probabilities": {},
                "phase_id": "phase_clearance",
            }
        phase_id = self._phase_id()
        candidate = SimpleNamespace(
            phase_id=phase_id,
            planning_time=float(simulation_time),
            plan=None,
        )
        try:
            probability = float(
                self.backend.collision_probability(
                    rssm_latent=np.asarray(latent, np.float32),
                    candidate=candidate,
                    seed=self.call_count,
                )
            )
            return {
                "status": "predicted",
                "valid_prediction": True,
                "predicted_collision_probability": probability,
                "maximum_collision_probability": probability,
                "vehicle_probabilities": {},
                "phase_id": phase_id,
                "checkpoint_id": self.backend.checkpoint_id,
                "control_approved": False,
            }
        except (KeyError, TypeError, ValueError, FloatingPointError):
            self.error_count += 1
            return {
                "status": "inference_error",
                "valid_prediction": False,
                "predicted_collision_probability": 1.0,
                "maximum_collision_probability": 1.0,
                "vehicle_probabilities": {},
                "phase_id": phase_id,
                "control_approved": False,
            }

    def _phase_id(self) -> str:
        active = {
            str(getattr(state, "movement_id", ""))
            for state in self.last_states
            if str(getattr(state, "vehicle_type", "")).upper() == "ICV"
        }
        active.discard("")
        if not active:
            return "phase_clearance"
        best = (0, "phase_clearance")
        for phase_id in self.phase_ids:
            record = self.phase_records.get(phase_id, {})
            movements = set(str(value) for value in record.get("movement_ids", ()))
            overlap = len(active & movements)
            if overlap > best[0]:
                best = (overlap, phase_id)
        return best[1]

    def audit(self) -> dict[str, Any]:
        result = dict(self.backend.audit())
        result.update(
            {
                "v39_diffusion_shadow_call_count": self.call_count,
                "v39_diffusion_shadow_no_latent_count": self.no_latent_count,
                "v39_diffusion_shadow_error_count": self.error_count,
                "v39_diffusion_shadow_lineage_status": self.lineage_status,
                "v39_diffusion_shadow_lineage_block_count": self.lineage_block_count,
                "expected_world_model_checkpoint_sha256": (
                    self.expected_world_model_checkpoint_sha256
                ),
                "active_world_model_checkpoint_sha256": (
                    self.active_world_model_checkpoint_sha256
                ),
                "v39_diffusion_shadow_control_enabled": False,
            }
        )
        return result


def build_v39_structured_vlm_provider(
    *,
    output_dir: Path,
    provider_name: str,
    junction_center: tuple[float, float],
    expected_hazard_codes: Sequence[str] = (),
) -> EpisodeVLMGuidanceCoordinator:
    provider = build_vlm_provider({"provider": provider_name})
    planner = StructuredVLMPlanner(
        provider,
        frequency_hz=0.5,
        reward_keys=(
            "throughput",
            "delay",
            "safety",
            "smooth_phase",
            "coordination_stability",
        ),
        hazard_code_vocabulary=tuple(
            sorted(set(str(value) for value in expected_hazard_codes))
        ),
    )
    center_x, center_y = (float(junction_center[0]), float(junction_center[1]))
    renderer = BEVRenderer(
        BEVBounds(
            center_x - 100.0, center_x + 100.0, center_y - 100.0, center_y + 100.0
        )
    )
    return EpisodeVLMGuidanceCoordinator(
        planner,
        renderer,
        output_dir=Path(output_dir),
        expected_hazard_codes=tuple(
            sorted(set(str(value) for value in expected_hazard_codes))
        ),
    )


def build_v39_diffusion_shadow_provider(
    *,
    checkpoint_dir: Path,
    replay_manifest_path: Path,
    phase_library: Mapping[str, Any],
    conflict_matrix: Mapping[str, Any],
    junction_center: tuple[float, float],
    policy_backend: Any,
    trajectory_samples: int = 8,
    source_latent_manifest_path: Path | None = None,
) -> V39PhaseDiffusionShadowProvider:
    checkpoint_dir = Path(checkpoint_dir).resolve()
    replay_manifest_path = Path(replay_manifest_path).resolve()
    manifest = json.loads(
        (checkpoint_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("approved_for_control") is not True:
        raise ValueError("v39 Diffusion shadow requires a reviewed checkpoint.")
    config_data = manifest["config"]
    config = DiffusionConfig(
        horizon=int(config_data["horizon"]),
        samples=int(trajectory_samples),
        diffusion_steps=int(config_data["diffusion_steps"]),
        maximum_agents=int(config_data["maximum_agents"]),
        trajectory_dimensions=int(config_data["trajectory_dimensions"]),
        beta_start=float(config_data["beta_start"]),
        beta_end=float(config_data["beta_end"]),
        trajectory_position_semantics=str(
            config_data.get(
                "trajectory_position_semantics", "absolute_normalized_junction"
            )
        ),
    )
    replay = json.loads(replay_manifest_path.read_text(encoding="utf-8"))
    phase_ids = tuple(str(value) for value in replay["phase_ids"])
    phase_records = {str(item["phase_id"]): item for item in phase_library["phases"]}
    scene_provider = CurrentTrafficSceneProvider(
        conflict_matrix,
        maximum_agents=config.maximum_agents,
        junction_center=junction_center,
    )
    backend = DiffusionPhaseRiskBackend(
        predictor=JAXNoisePredictor(checkpoint_dir),
        config=config,
        scene_provider=scene_provider,
        phase_library=phase_records,
        phase_ids=phase_ids,
        guard=DiffusionConditionGuard.load(checkpoint_dir / "condition_guard.npz"),
        probability_calibrator=ProbabilityCalibrator.load(
            checkpoint_dir / "probability_calibrator.json"
        ),
    )
    expected_hash: str | None = None
    lineage_status = "unverified"
    if source_latent_manifest_path is not None:
        source_path = Path(source_latent_manifest_path).resolve()
        try:
            source_manifest = json.loads(source_path.read_text(encoding="utf-8"))
            value = source_manifest.get("world_model_checkpoint_sha256")
            expected_hash = str(value) if value else None
        except (OSError, json.JSONDecodeError, TypeError):
            lineage_status = "manifest_missing"
        else:
            active_hash = str(
                getattr(policy_backend, "world_model_checkpoint_id", "")
            )
            if expected_hash and active_hash:
                lineage_status = (
                    "matched" if expected_hash == active_hash else "mismatch"
                )
            else:
                lineage_status = "hash_missing"
    active_hash = str(getattr(policy_backend, "world_model_checkpoint_id", ""))
    return V39PhaseDiffusionShadowProvider(
        backend=backend,
        scene_provider=scene_provider,
        policy_backend=policy_backend,
        phase_records=phase_records,
        phase_ids=phase_ids,
        lineage_status=lineage_status,
        expected_world_model_checkpoint_sha256=expected_hash,
        active_world_model_checkpoint_sha256=active_hash or None,
    )


def build_v39_optional_providers(
    *,
    coordination: Mapping[str, Any],
    output_dir: Path,
    project_root: Path,
    policy_backend: Any,
    movement_map: Mapping[str, Any],
    conflict_matrix: Mapping[str, Any],
    phase_library: Mapping[str, Any],
    junction_center: tuple[float, float],
) -> tuple[Any | None, V39PhaseDiffusionShadowProvider | None]:
    """Build explicitly configured read-only System-2 providers."""

    vlm_provider = None
    provider_name = str(coordination.get("v39_vlm_provider", "")).strip()
    if provider_name:
        vlm_provider = build_v39_structured_vlm_provider(
            output_dir=Path(output_dir) / "vlm",
            provider_name=provider_name,
            junction_center=junction_center,
            expected_hazard_codes=tuple(
                str(value)
                for value in coordination.get("v39_vlm_expected_hazard_codes", ())
            ),
        )

    diffusion_provider = None
    if bool(coordination.get("v39_diffusion_shadow_enabled", False)):
        checkpoint_value = coordination.get("v39_diffusion_checkpoint")
        replay_value = coordination.get("v39_diffusion_replay_manifest")
        if not checkpoint_value or not replay_value:
            raise ValueError(
                "v39 Diffusion shadow requires checkpoint and replay manifest paths."
            )

        def resolve(value: Any) -> Path:
            path = Path(str(value))
            return path if path.is_absolute() else Path(project_root) / path

        diffusion_provider = build_v39_diffusion_shadow_provider(
            checkpoint_dir=resolve(checkpoint_value),
            replay_manifest_path=resolve(replay_value),
            phase_library=phase_library,
            conflict_matrix=conflict_matrix,
            junction_center=junction_center,
            policy_backend=policy_backend,
            trajectory_samples=int(coordination.get("v39_diffusion_shadow_samples", 8)),
            source_latent_manifest_path=(
                resolve(coordination["v39_diffusion_source_latent_manifest"])
                if coordination.get("v39_diffusion_source_latent_manifest")
                else None
            ),
        )
    return vlm_provider, diffusion_provider
