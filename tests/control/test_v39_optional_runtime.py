from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.control.v39_optional_runtime import V39PhaseDiffusionShadowProvider


class _Backend:
    checkpoint_id = "diffusion-shadow-test"

    def __init__(self) -> None:
        self.calls = 0

    def collision_probability(self, *, rssm_latent, candidate, seed):
        self.calls += 1
        assert np.asarray(rssm_latent).shape == (4,)
        assert candidate.phase_id == "phase_clearance"
        assert seed == 1
        return 0.25

    def audit(self):
        return {
            "reservation_diffusion_prediction_count": self.calls,
            "reservation_diffusion_ood_count": 0,
        }


class _Scene:
    def update(self, states):
        self.states = tuple(states)


class _Policy:
    latest_latent = np.ones(4, np.float32)


def test_v39_diffusion_shadow_provider_is_read_only_and_causal() -> None:
    backend = _Backend()
    provider = V39PhaseDiffusionShadowProvider(
        backend=backend,
        scene_provider=_Scene(),
        policy_backend=_Policy(),
        phase_records={"phase_clearance": {"movement_ids": []}},
        phase_ids=("phase_clearance",),
    )
    provider.update(
        (SimpleNamespace(vehicle_id="icv", vehicle_type="ICV", movement_id="E_L"),)
    )
    result = provider.predict(simulation_time=1.0, scene=object())
    assert result["status"] == "predicted"
    assert result["predicted_collision_probability"] == 0.25
    assert result["control_approved"] is False
    assert backend.calls == 1
    assert provider.audit()["v39_diffusion_shadow_control_enabled"] is False


def test_v39_diffusion_shadow_fails_closed_without_previous_latent() -> None:
    provider = V39PhaseDiffusionShadowProvider(
        backend=_Backend(),
        scene_provider=_Scene(),
        policy_backend=SimpleNamespace(latest_latent=None),
        phase_records={"phase_clearance": {"movement_ids": []}},
        phase_ids=("phase_clearance",),
    )
    result = provider.predict(simulation_time=0.0, scene=object())
    assert result["status"] == "no_causal_latent"
    assert result["valid_prediction"] is False
    assert result["maximum_collision_probability"] == 1.0


def test_v39_diffusion_shadow_fails_closed_on_world_model_lineage_mismatch() -> None:
    provider = V39PhaseDiffusionShadowProvider(
        backend=_Backend(),
        scene_provider=_Scene(),
        policy_backend=SimpleNamespace(
            latest_latent=np.zeros(4, np.float32),
            world_model_checkpoint_id="active-world-model",
        ),
        phase_records={"phase_clearance": {"movement_ids": []}},
        phase_ids=("phase_clearance",),
        lineage_status="mismatch",
        expected_world_model_checkpoint_sha256="trained-world-model",
        active_world_model_checkpoint_sha256="active-world-model",
    )
    result = provider.predict(simulation_time=0.0, scene=object())
    assert result["status"] == "lineage_mismatch"
    assert result["predicted_collision_probability"] == 1.0
    audit = provider.audit()
    assert audit["v39_diffusion_shadow_lineage_block_count"] == 1
    assert audit["v39_diffusion_shadow_control_enabled"] is False
