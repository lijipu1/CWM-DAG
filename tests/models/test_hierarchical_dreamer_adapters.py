from __future__ import annotations

import numpy as np
import pytest
from types import SimpleNamespace

from src.models.diffusion_wm import (
    ConditionalLatentDiffusion,
    DiffusionCondition,
    DiffusionConfig,
)
from src.models.dreamerv3_vehicle import DreamerV3VehicleAgent, VehiclePolicyLogits
from src.models.vlm_planner import EpisodeVLMGuidanceCoordinator, StructuredVLMPlanner


class _Provider:
    def __init__(self, payload):
        self.payload = payload

    def infer(self, *, bev, prompt):
        del bev, prompt
        return self.payload


class _SequenceProvider:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.prompts = []

    def infer(self, *, bev, prompt):
        del bev
        self.prompts.append(prompt)
        return self.payloads.pop(0)


class _NoisePredictor:
    checkpoint_id = "test_diffusion_checkpoint"

    def predict_noise(self, noisy_trajectory, diffusion_step, condition):
        del diffusion_step, condition
        return np.zeros_like(noisy_trajectory)


class _VehiclePolicy:
    checkpoint_id = "test_vehicle_actor"
    roadside_latent_conditioned = True

    def logits(self, vehicle_latent, roadside_latent_context):
        del vehicle_latent, roadside_latent_context
        return VehiclePolicyLogits(np.array([3.0, 1.0]), np.array([1.0, 2.0, 0.0, -1.0]))


def test_vlm_guidance_is_bounded_and_deferred_to_next_episode() -> None:
    planner = StructuredVLMPlanner(
        _Provider(
            {
                "minimum_ttc_delta": 0.5,
                "minimum_pet_delta": 0.2,
                "collision_threshold_multiplier": 0.8,
                "reward_multipliers": {"safety": 1.1},
                "hazard_codes": ["LOW_FRICTION"],
                "confidence": 0.9,
            }
        ),
        reward_keys=("safety",),
    )
    decision = planner.evaluate(
        simulation_time=2.0,
        current_episode=4,
        bev=np.zeros((8, 8)),
        structured_scene={},
    )
    assert decision.accepted
    assert decision.guidance.applicable_from_episode == 5
    assert decision.guidance.minimum_ttc_delta == 0.5


def test_vlm_rejects_unregistered_reward_adjustment() -> None:
    planner = StructuredVLMPlanner(
        _Provider({"reward_multipliers": {"hidden_reward": 1.1}}),
        reward_keys=("safety",),
    )
    decision = planner.evaluate(simulation_time=2.0, current_episode=0, bev=None, structured_scene={})
    assert not decision.accepted


def test_vlm_coordinator_only_activates_pending_guidance_at_episode_boundary(tmp_path) -> None:
    planner = StructuredVLMPlanner(
        _Provider(
            {
                "minimum_ttc_delta": 0.5,
                "hazard_codes": ["LOW_FRICTION"],
                "confidence": 0.9,
            }
        )
    )

    class Renderer:
        def render(self, states):
            del states
            return np.zeros((32, 32, 3), np.uint8)

    coordinator = EpisodeVLMGuidanceCoordinator(
        planner,
        Renderer(),
        output_dir=tmp_path,
        event_codes=("UNCLASSIFIED_SCENE_CHANGE",),
        expected_hazard_codes=("LOW_FRICTION",),
        structured_scene_provider=lambda: {"scene_change_active": True},
    )
    context = SimpleNamespace(
        simulation_time=0.0,
        vehicle_states=(),
        candidates=(),
        current_phase_id="phase_clearance",
        clearance_required=False,
    )
    assert coordinator(context).minimum_ttc_delta == 0.0
    assert coordinator.pending_guidance is not None
    coordinator.begin_episode(1)
    assert coordinator.active_guidance.minimum_ttc_delta == 0.5
    assert coordinator.audit()["expected_hazard_hit_count"] == 1
    assert coordinator.audit()["hazard_false_positive_count"] == 0


def test_vlm_coordinator_counts_pre_event_hazard_as_false_positive(tmp_path) -> None:
    planner = StructuredVLMPlanner(
        _Provider({"hazard_codes": ["LOW_FRICTION"], "confidence": 0.9})
    )

    class Renderer:
        def render(self, states):
            del states
            return np.zeros((32, 32, 3), np.uint8)

    coordinator = EpisodeVLMGuidanceCoordinator(
        planner,
        Renderer(),
        output_dir=tmp_path,
        expected_hazard_codes=("LOW_FRICTION",),
        structured_scene_provider=lambda: {"scene_change_active": False},
    )
    context = SimpleNamespace(
        simulation_time=0.0,
        vehicle_states=(),
        candidates=(),
        current_phase_id="phase_clearance",
        clearance_required=False,
    )

    coordinator(context)

    assert coordinator.audit()["expected_hazard_hit_count"] == 0
    assert coordinator.audit()["hazard_false_positive_count"] == 1


def test_vlm_requeries_hazard_that_contradicts_structured_sensor_evidence() -> None:
    provider = _SequenceProvider(
        [
            {"hazard_codes": ["LOW_FRICTION_WEATHER"], "confidence": 0.9},
            {
                "minimum_ttc_delta": 0.9,
                "minimum_pet_delta": 0.7,
                "collision_threshold_multiplier": 0.6,
                "reward_multipliers": {"safety": 1.1},
                "hazard_codes": ["CONFLICT_ZONE_OBSTACLE"],
                "confidence": 0.9,
            },
        ]
    )
    planner = StructuredVLMPlanner(
        provider,
        reward_keys=("safety",),
        hazard_code_vocabulary=(
            "LOW_FRICTION_WEATHER",
            "CONFLICT_ZONE_OBSTACLE",
            "EMERGENCY_VEHICLE_PRIORITY",
        ),
    )

    decision = planner.evaluate(
        simulation_time=5.0,
        current_episode=0,
        bev=np.zeros((8, 8, 3), np.uint8),
        structured_scene={
            "scene_change_active": True,
            "stationary_conflict_zone_vehicle": {"present": True},
        },
        event_codes=("UNCLASSIFIED_SCENE_CHANGE",),
    )

    assert decision.accepted
    assert decision.guidance.hazard_codes == ("CONFLICT_ZONE_OBSTACLE",)
    assert decision.guidance.source == "vlm_structured_output_grounding_retry"
    assert decision.reason_codes[0] == "semantic_grounding_retry"
    assert len(provider.prompts) == 2
    assert provider.prompts[1]["semantic_grounding_verdict"][
        "supported_hazard_codes"
    ] == ["CONFLICT_ZONE_OBSTACLE"]


def test_vlm_rejects_persistently_ungrounded_hazard_output() -> None:
    wrong = {"hazard_codes": ["LOW_FRICTION_WEATHER"], "confidence": 0.9}
    planner = StructuredVLMPlanner(
        _SequenceProvider([wrong, wrong]),
        hazard_code_vocabulary=(
            "LOW_FRICTION_WEATHER",
            "CONFLICT_ZONE_OBSTACLE",
            "EMERGENCY_VEHICLE_PRIORITY",
        ),
    )

    decision = planner.evaluate(
        simulation_time=0.0,
        current_episode=0,
        bev=None,
        structured_scene={"scene_change_active": False},
    )

    assert not decision.accepted
    assert decision.guidance.hazard_codes == ()


def test_vlm_coordinator_preserves_transient_hazard_until_episode_boundary(
    tmp_path,
) -> None:
    provider = _SequenceProvider(
        [
            {"hazard_codes": ["CONFLICT_ZONE_OBSTACLE"], "confidence": 0.9},
            {"hazard_codes": [], "confidence": 0.9},
        ]
    )
    planner = StructuredVLMPlanner(
        provider,
        frequency_hz=None,
        hazard_code_vocabulary=(
            "LOW_FRICTION_WEATHER",
            "CONFLICT_ZONE_OBSTACLE",
            "EMERGENCY_VEHICLE_PRIORITY",
        ),
    )

    class Renderer:
        def render(self, states):
            del states
            return np.zeros((32, 32, 3), np.uint8)

    scene = {
        "scene_change_active": True,
        "event_trigger_codes": ("UNCLASSIFIED_SCENE_CHANGE",),
        "stationary_conflict_zone_vehicle": {"present": True},
    }
    coordinator = EpisodeVLMGuidanceCoordinator(
        planner,
        Renderer(),
        output_dir=tmp_path,
        structured_scene_provider=lambda: scene,
    )
    context = SimpleNamespace(
        simulation_time=5.0,
        vehicle_states=(),
        candidates=(),
        current_phase_id="phase_clearance",
        clearance_required=False,
    )

    coordinator(context)
    scene.clear()
    scene.update({"scene_change_active": False, "event_trigger_codes": ()})
    context.simulation_time = 13.0
    coordinator(context)
    coordinator.begin_episode(1)

    assert coordinator.active_guidance.hazard_codes == (
        "CONFLICT_ZONE_OBSTACLE",
    )


def test_diffusion_forecast_probability_is_finite() -> None:
    config = DiffusionConfig(horizon=3, samples=4, diffusion_steps=2, maximum_agents=2)
    model = ConditionalLatentDiffusion(_NoisePredictor(), config)
    condition = DiffusionCondition(
        rssm_latent=np.zeros(4),
        phase_embedding=np.zeros(2),
        agent_mask=np.ones(2),
        collision_pairs=np.array([[0, 1]]),
        collision_radii=np.ones(2) * 0.5,
    )
    forecast = model.forecast(phase_id="phase_test", condition=condition, seed=7)
    assert forecast.trajectory_samples.shape == (4, 3, 2, 4)
    assert 0.0 <= forecast.collision_probability <= 1.0
    assert np.isfinite(forecast.trajectory_samples).all()


def test_vehicle_actor_not_called_for_hdv_or_ungranted_icv() -> None:
    policy = _VehiclePolicy()
    agent = DreamerV3VehicleAgent(policy)
    hdv = agent.decide(
        vehicle_type="HDV",
        grant_valid=False,
        safety_allowed=False,
        inside_conflict_zone=False,
        vehicle_latent=np.zeros(2),
        roadside_latent_context=np.zeros(2),
    )
    icv = agent.decide(
        vehicle_type="ICV",
        grant_valid=False,
        safety_allowed=False,
        inside_conflict_zone=False,
        vehicle_latent=np.zeros(2),
        roadside_latent_context=np.zeros(2),
    )
    assert not hdv.actor_called and hdv.requested_control_mode == "NO_AGENT"
    assert not icv.actor_called and icv.requested_control_mode == "SUMO_WAIT"


def test_wait_has_no_motion_action() -> None:
    agent = DreamerV3VehicleAgent(_VehiclePolicy())
    decision = agent.decide(
        vehicle_type="ICV",
        grant_valid=True,
        safety_allowed=True,
        inside_conflict_zone=False,
        vehicle_latent=np.zeros(2),
        roadside_latent_context=np.zeros(2),
    )
    assert decision.tactical_action == "WAIT"
    assert decision.motion_action is None
    assert decision.requested_control_mode == "SUMO_WAIT"


def test_long_wait_override_enters_only_after_hard_safety_mask() -> None:
    agent = DreamerV3VehicleAgent(_VehiclePolicy())
    decision = agent.decide(
        vehicle_type="ICV",
        grant_valid=True,
        safety_allowed=True,
        inside_conflict_zone=False,
        vehicle_latent=np.zeros(2),
        roadside_latent_context=np.zeros(2),
        force_safe_enter=True,
    )

    assert decision.tactical_action == "ENTER"
    assert decision.motion_action == "KEEP"
    assert decision.requested_control_mode == "DREAMER_ENTER"
    assert decision.reason_code == "authorized_starvation_enter_override"


def test_crossing_commitment_masks_wait_without_bypassing_motion_actor() -> None:
    agent = DreamerV3VehicleAgent(_VehiclePolicy())
    decision = agent.decide(
        vehicle_type="ICV",
        grant_valid=True,
        safety_allowed=True,
        inside_conflict_zone=False,
        execution_right=True,
        vehicle_latent=np.zeros(2),
        roadside_latent_context=np.zeros(2),
    )

    assert decision.tactical_action == "ENTER"
    assert decision.motion_action == "KEEP"
    assert decision.requested_control_mode == "DREAMER_ENTER"


def test_low_confidence_wait_yields_to_hard_safe_grant() -> None:
    class LowConfidenceWaitPolicy(_VehiclePolicy):
        def logits(self, vehicle_latent, roadside_latent_context):
            del vehicle_latent, roadside_latent_context
            return VehiclePolicyLogits(
                np.array([0.1, 0.0]), np.array([1.0, 2.0, 0.0, -1.0])
            )

    agent = DreamerV3VehicleAgent(
        LowConfidenceWaitPolicy(), minimum_wait_probability=0.6
    )
    decision = agent.decide(
        vehicle_type="ICV",
        grant_valid=True,
        safety_allowed=True,
        inside_conflict_zone=False,
        vehicle_latent=np.zeros(2),
        roadside_latent_context=np.zeros(2),
    )

    assert decision.tactical_action == "ENTER"
    assert decision.motion_action == "KEEP"
    assert decision.requested_control_mode == "DREAMER_ENTER"
    assert decision.reason_code == "authorized_low_confidence_wait_enter_override"


def test_vehicle_policy_requires_reviewed_checkpoint() -> None:
    class InvalidPolicy(_VehiclePolicy):
        checkpoint_id = ""

    with pytest.raises(ValueError):
        DreamerV3VehicleAgent(InvalidPolicy())


def test_vehicle_policy_requires_trained_roadside_latent_conditioning() -> None:
    class UnconditionedPolicy(_VehiclePolicy):
        roadside_latent_conditioned = False

    with pytest.raises(ValueError, match="Roadside latent context"):
        DreamerV3VehicleAgent(UnconditionedPolicy())
