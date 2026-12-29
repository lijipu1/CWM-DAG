from pathlib import Path

import numpy as np
import pytest

from src.agents.roadside.latent_export import (
    LATENT_SCHEMA_JOINT,
    LATENT_SCHEMA_V26,
    _compact_unicode_array,
    _load_npz_fields,
    _runtime_equivalent_latents,
    _posterior_export_contract,
    export_roadside_posterior_latents,
    _write_streamed_latent_npz,
)
from src.agents.roadside.v26_replay import (
    V26_EXECUTION_DYNAMICS_CONTRACT,
    V26_REPLAY_SCHEMA,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_interface_checkpoint_cannot_be_used_as_reviewed_latent_source(
    tmp_path: Path,
) -> None:
    with pytest.raises(RuntimeError, match="not approved"):
        export_roadside_posterior_latents(
            replay_path=PROJECT_ROOT
            / "outputs/hierarchical_dreamer/roadside_replay_v1/roadside_replay_v1.npz",
            replay_manifest_path=PROJECT_ROOT
            / "outputs/hierarchical_dreamer/roadside_replay_v1/manifest.json",
            checkpoint_dir=PROJECT_ROOT
            / "outputs/hierarchical_dreamer/roadside_world_model_single_batch/final_checkpoint",
            output_dir=tmp_path,
        )


def test_joint_latent_contract_uses_previous_action_and_stable_source_scene() -> None:
    contract = _posterior_export_contract(
        {
            "schema_version": "roadside_joint_replay_v1_causal",
            "action_key": "joint_action",
            "posterior_action_semantics": "previous_joint_action_t_minus_1",
            "current_action_in_source_latent_count": 0,
            "action_alignment": {
                "source_latent": (
                    "posterior(observation_t, previous_joint_action_t_minus_1)"
                )
            },
        }
    )

    assert contract["causal"]
    assert contract["alignment_valid"]
    assert contract["posterior_action_key"] == "previous_joint_action"
    assert contract["observation_key"] == "source_observation"
    assert contract["latent_schema"] == LATENT_SCHEMA_JOINT


def test_joint_latent_contract_rejects_current_action_leakage() -> None:
    contract = _posterior_export_contract(
        {
            "schema_version": "roadside_joint_replay_v1_causal",
            "action_key": "joint_action",
            "posterior_action_semantics": "previous_joint_action_t_minus_1",
            "current_action_in_source_latent_count": 1,
            "action_alignment": {
                "source_latent": (
                    "posterior(observation_t, previous_joint_action_t_minus_1)"
                )
            },
        }
    )

    assert not contract["alignment_valid"]


def test_v26_latent_contract_requires_frozen_execution_dynamics() -> None:
    manifest = {
        "schema_version": V26_REPLAY_SCHEMA,
        "action_key": "joint_action",
        "posterior_action_semantics": "previous_joint_action_t_minus_1",
        "current_action_in_source_latent_count": 0,
        "contains_diffusion_training_fields": True,
        "execution_dynamics_contract": V26_EXECUTION_DYNAMICS_CONTRACT,
        "action_alignment": {
            "source_latent": (
                "posterior(observation_t, previous_joint_action_t_minus_1)"
            )
        },
    }

    contract = _posterior_export_contract(manifest)
    assert contract["alignment_valid"]
    assert contract["latent_schema"] == LATENT_SCHEMA_V26

    stale = dict(manifest)
    stale["execution_dynamics_contract"] = {
        "moving_irreversible_fallback": "sumo_native_until_entry_or_clearance"
    }
    assert not _posterior_export_contract(stale)["alignment_valid"]


class _FakeRuntimeUpdater:
    def __init__(self) -> None:
        self.reset_count = 0
        self.carry = 0.0
        self.actions: list[float] = []

    def reset(self) -> None:
        self.reset_count += 1
        self.carry = 0.0

    def step(self, observation, mask, action, *, is_first):
        del mask
        action_value = float(np.asarray(action).reshape(-1)[0])
        self.actions.append(action_value)
        self.carry += (
            float(np.asarray(observation).reshape(-1)[0])
            + action_value
            + float(is_first)
        )
        return np.asarray((self.carry, action_value), np.float32)


def test_runtime_equivalent_export_replays_online_step_order_and_resets() -> None:
    updater = _FakeRuntimeUpdater()
    arrays = {
        "episode_id": np.asarray((0, 0, 1), np.int32),
        "is_first": np.asarray((1, 0, 1), bool),
        "seed": np.asarray((7, 7, 7), np.int32),
        "observation": np.asarray(((1.0,), (2.0,), (3.0,)), np.float32),
        "mask": np.ones((3, 1), np.float32),
        "previous_action": np.asarray(((0.0,), (0.5,), (0.25,)), np.float32),
    }

    latent = _runtime_equivalent_latents(
        arrays=arrays,
        updater=updater,
        observation_key="observation",
        observation_mask_key="mask",
        posterior_action_key="previous_action",
        latent_dimension=2,
    )

    assert updater.reset_count == 2
    assert updater.actions == [0.0, 0.5, 0.25]
    np.testing.assert_allclose(
        latent,
        np.asarray(((2.0, 0.0), (4.5, 0.5), (4.25, 0.25)), np.float32),
    )


def test_runtime_equivalent_export_rejects_internal_episode_reset() -> None:
    arrays = {
        "episode_id": np.asarray((0, 0), np.int32),
        "is_first": np.asarray((1, 1), bool),
        "seed": np.asarray((7, 7), np.int32),
        "observation": np.ones((2, 1), np.float32),
        "mask": np.ones((2, 1), np.float32),
        "previous_action": np.zeros((2, 1), np.float32),
    }

    with pytest.raises(RuntimeError, match="unexpected internal reset"):
        _runtime_equivalent_latents(
            arrays=arrays,
            updater=_FakeRuntimeUpdater(),
            observation_key="observation",
            observation_mask_key="mask",
            posterior_action_key="previous_action",
            latent_dimension=2,
        )


def test_latent_export_npz_loader_honors_required_and_optional_fields(
    tmp_path: Path,
) -> None:
    path = tmp_path / "payload.npz"
    required = np.arange(4, dtype=np.int32)
    optional = np.ones((2, 2), np.float32)
    unused = np.ones((64, 64), np.float32)
    np.savez_compressed(
        path,
        required=required,
        optional=optional,
        unused_audit_tensor=unused,
    )

    arrays, loaded_bytes = _load_npz_fields(
        path,
        ("required",),
        optional_fields=("optional", "absent_optional"),
        artifact_name="test payload",
    )

    assert set(arrays) == {"required", "optional"}
    assert loaded_bytes == required.nbytes + optional.nbytes


def test_latent_export_compacts_unicode_padding_without_changing_ids() -> None:
    padded = np.asarray(
        [["veh_00001_N_S", ""], ["veh_00002_E_L", "veh_3"]],
        dtype="U96",
    )

    compact = _compact_unicode_array(padded)

    np.testing.assert_array_equal(compact, padded)
    assert compact.dtype.itemsize < padded.dtype.itemsize
    assert compact.nbytes < padded.nbytes


def test_latent_export_streamed_npz_is_numpy_compatible(tmp_path: Path) -> None:
    replay_path = tmp_path / "replay.npz"
    output_path = tmp_path / "latent.npz"
    joint_mask = np.asarray([[1, 0], [0, 1]], np.float32)
    np.savez_compressed(
        replay_path,
        scenario_id=np.asarray(["scenario_a", "scenario_b"], dtype="U96"),
        joint_action=np.zeros((2, 8), np.float32),
        joint_action_mask=joint_mask,
        guidance=np.ones((2, 8), np.float32),
        source_icv_slot_ids=np.asarray([["veh_1", ""], ["", "veh_2"]], dtype="U96"),
        source_hdv_slot_ids=np.full((2, 2), "", dtype="U96"),
        policy_source=np.asarray(["model", "model"], dtype="U128"),
    )
    identity = {
        "episode_id": np.asarray((0, 0), np.int32),
        "simulation_time": np.asarray((0.0, 0.2), np.float32),
        "seed": np.asarray((7, 7), np.int32),
    }
    latent = np.arange(8, dtype=np.float32).reshape(2, 4)

    audit = _write_streamed_latent_npz(
        path=output_path,
        latent=latent,
        identity_arrays=identity,
        replay_path=replay_path,
        payload_fields=(
            "scenario_id",
            "joint_action",
            "joint_action_mask",
            "guidance",
            "source_icv_slot_ids",
            "source_hdv_slot_ids",
            "policy_source",
        ),
        joint_replay=True,
    )

    with np.load(output_path, allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload["latent"], latent)
        np.testing.assert_array_equal(payload["request_mask"], joint_mask)
        np.testing.assert_array_equal(payload["source_row_index"], [0, 1])
        np.testing.assert_array_equal(
            payload["source_icv_slot_ids"],
            [["veh_1", ""], ["", "veh_2"]],
        )
    assert audit["maximum_simultaneous_replay_payload_fields"] == 1
    assert audit["source_contains_request_mask"] is False
    assert audit["payload_dtype_after"]["source_icv_slot_ids"] == "<U5"
