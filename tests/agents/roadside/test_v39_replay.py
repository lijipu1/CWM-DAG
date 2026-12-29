from __future__ import annotations

import numpy as np

from src.agents.roadside.v39_imagined_actor_critic import (
    build_v39_sequence_sampling_strata,
    stratified_v39_sequence_positions,
)
from src.agents.roadside.v39_observation import V39SceneEncoding
from src.agents.roadside.v39_replay import (
    V39_COST_FIELDS,
    V39_MODEL_REWARD_SEMANTICS,
    V39_OPTION_RETURN_SEMANTICS,
    V39DecisionEvents,
    V39ReplayConfig,
    V39ReplayRecorder,
    normalized_discounted_option_returns,
)
from src.agents.roadside.v39_replay_merge import (
    matched_option_advantage_targets,
)
from src.agents.roadside.world_model import (
    load_roadside_sequences,
    roadside_sequence_batch,
)
from src.env.state_reader import VehicleState


def _encoding(value: float) -> V39SceneEncoding:
    return V39SceneEncoding(
        value=np.full(12, value, np.float32),
        valid_mask=np.ones(12, np.float32),
        icv_slot_vehicle_ids=("icv", *(None for _ in range(31))),
        hdv_slot_vehicle_ids=tuple(None for _ in range(32)),
        base_observation_dimension=4,
    )


def _state(
    distance: float,
    speed: float,
    *,
    acceleration: float = 0.0,
    vehicle_id: str = "icv",
    vehicle_type: str = "ICV",
    waiting_time: float = 0.0,
) -> VehicleState:
    return VehicleState(
        simulation_time=0.0,
        vehicle_id=vehicle_id,
        vehicle_type=vehicle_type,
        movement_id="E_S",
        approach="E",
        turn="S",
        edge_id="east",
        lane_id="east_0",
        lane_position=0.0,
        x=0.0,
        y=0.0,
        speed=speed,
        acceleration=acceleration,
        waiting_time=waiting_time,
        time_loss=0.0,
        inside_target_junction=False,
        distance_to_stop_line=distance,
    )


def test_v39_replay_keeps_raw_execution_difference_and_policy_failure(tmp_path) -> None:
    recorder = V39ReplayRecorder(
        V39ReplayConfig(
            seed=7,
            scenario_id="unit",
            curriculum_stage_id=0,
            icv_penetration=1.0,
            target_vehicles_per_hour=200.0,
        )
    )
    raw = np.zeros(128, np.float32)
    raw[:4] = (0.9, 0.79, 0.0, 0.0)
    model_action = raw.copy()
    model_action[1] = 0.8
    executed = np.zeros(128, np.float32)
    mask = np.zeros(32, np.float32)
    mask[0] = 1.0
    recorder.append_decision(
        encoding=_encoding(0.0),
        raw_action=raw,
        model_action=model_action,
        executed_action=executed,
        active_slot_mask=mask,
        selected_slot_mask=mask,
        simulation_time=0.0,
        vehicle_states=(_state(20.0, 6.0),),
        service_age_by_vehicle={"icv": 0.0},
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        events=V39DecisionEvents(st_graph_rejection_count=1),
    )
    recorder.append_decision(
        encoding=_encoding(1.0),
        raw_action=raw,
        model_action=model_action,
        executed_action=model_action,
        active_slot_mask=mask,
        selected_slot_mask=mask,
        simulation_time=0.2,
        vehicle_states=(_state(18.8, 6.0),),
        service_age_by_vehicle={"icv": 0.2},
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        events=V39DecisionEvents(),
    )
    recorder.finalize(
        final_encoding=_encoding(2.0),
        final_states=(_state(17.6, 6.0),),
        final_simulation_time=0.4,
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
    )
    manifest = recorder.save(tmp_path)

    with np.load(manifest["replay_path"], allow_pickle=False) as replay:
        assert np.array_equal(replay["joint_action"][0], model_action)
        assert np.array_equal(replay["raw_actor_action"][0], raw)
        assert np.array_equal(replay["executed_action"][0], executed)
        assert replay["policy_failure"][0] == 1
        rejection_index = V39_COST_FIELDS.index("st_graph_rejection")
        assert replay["cost_vector"][0, rejection_index] == 1.0
        assert "option_return_target" in replay.files
    assert manifest["policy_failures_retained"] is True
    assert manifest["teacher_target_count"] == 0
    assert manifest["raw_actor_action_is_world_model_input"] is False
    assert manifest["decoded_semantic_action_is_world_model_input"] is True
    assert manifest["executed_action_is_actor_target"] is False
    assert manifest["option_return_semantics"] == V39_OPTION_RETURN_SEMANTICS
    assert manifest["option_reward_target_key"] == "option_return_target"
    assert manifest["world_model_reward_key"] == "model_reward"
    assert manifest["model_reward_semantics"] == V39_MODEL_REWARD_SEMANTICS
    assert manifest["reward_config"]["service_debt_weight"] == 0.5
    assert manifest["reward_config"]["service_debt_tail_fraction"] == 0.8
    assert manifest["reward_config"]["maximum_service_debt_excess_seconds"] == 40.0

    dataset = load_roadside_sequences(
        manifest["replay_path"],
        sequence_length=2,
        train_seeds=(13,),
        validation_seeds=(7,),
        validation_tail_fraction=0.0,
    )
    batch = roadside_sequence_batch(
        dataset,
        split="validation",
        batch_size=1,
    )
    assert batch["is_first"].dtype == np.bool_
    assert batch["option_return_target"].shape == (1, 2)


def test_v39_winner_anchor_fields_reach_sequence_batch(tmp_path) -> None:
    count = 4
    replay_path = tmp_path / "anchor_replay.npz"
    arrays = {
        "target_observation": np.zeros((count, 2), np.float32),
        "target_observation_mask": np.ones((count, 2), np.float32),
        "joint_action": np.zeros((count, 128), np.float32),
        "joint_action_mask": np.ones((count, 32), np.float32),
        "selected_action_mask": np.ones((count, 32), np.float32),
        "reward": np.zeros(count, np.float32),
        "model_reward": np.zeros(count, np.float32),
        "continuation": np.asarray((1, 0, 1, 0), np.float32),
        "is_first": np.asarray((1, 0, 1, 0), np.uint8),
        "episode_id": np.asarray((0, 0, 1, 1), np.int32),
        "seed": np.asarray((7, 7, 42, 42), np.int32),
        "option_reference_action": np.zeros((count, 128), np.float32),
        "option_reference_selected_action_mask": np.ones(
            (count, 32), np.float32
        ),
        "option_advantage_target": np.zeros(count, np.float32),
        "option_advantage_mask": np.ones(count, np.uint8),
    }
    np.savez(replay_path, **arrays)

    dataset = load_roadside_sequences(
        replay_path,
        sequence_length=2,
        train_seeds=(7,),
        validation_seeds=(42,),
    )
    batch = roadside_sequence_batch(dataset, split="train", batch_size=1)

    assert batch["selected_action_mask"].shape == (1, 2, 32)
    assert batch["option_reference_selected_action_mask"].shape == (1, 2, 32)


def test_v39_option_return_is_discounted_normalized_and_episode_bounded() -> None:
    result = normalized_discounted_option_returns(
        np.asarray((1.0, -1.0, 3.0, 100.0), np.float32),
        np.asarray((1.0, 0.0, 1.0, 0.0), np.float32),
        np.asarray((0, 0, 1, 1), np.int32),
        horizon_steps=3,
        discount=0.5,
    )

    np.testing.assert_allclose(
        result,
        np.asarray((1.0 / 3.0, -1.0, 53.0 / 1.5, 100.0), np.float32),
    )


def test_v39_matched_option_advantage_uses_bounded_pre_action_state() -> None:
    actions = np.zeros((4, 8), np.float32)
    actions[0, 2] = 0.0
    actions[1, 2] = 0.4
    actions[2, 2] = 0.8
    actions[3, 2] = 1.0
    masks = np.zeros((4, 2), np.float32)
    masks[:3, 0] = 1.0
    selected_masks = masks.copy()
    selected_masks[0] = 0.0
    observations = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.001, 0.001, 0.001),
            (0.5, 0.5, 0.5),
            (0.0, 0.0, 0.0),
        ),
        np.float32,
    )
    fields, stats = matched_option_advantage_targets(
        {
            "joint_action": actions,
            "joint_action_mask": masks,
            "selected_action_mask": selected_masks,
            "option_return_target": np.asarray((0.5, 0.7, 0.1, 1.0), np.float32),
            "seed": np.asarray((7, 7, 7, 42), np.int32),
            "simulation_time": np.asarray((1.0, 1.0, 1.0, 1.0), np.float32),
            "observation": observations,
            "observation_mask": np.ones_like(observations),
        }
    )

    assert stats["option_advantage_pair_count"] == 2
    assert stats["option_advantage_active_row_count"] == 3
    assert np.isclose(stats["option_advantage_coverage"], 2.0 / 3.0)
    assert fields["option_advantage_reference_row"].tolist() == [1, 0, -1, -1]
    np.testing.assert_allclose(
        fields["option_advantage_target"], (-0.2, 0.2, 0.0, 0.0)
    )
    np.testing.assert_array_equal(
        fields["option_reference_action"][0], actions[1]
    )
    np.testing.assert_array_equal(
        fields["option_reference_selected_action_mask"][0], selected_masks[1]
    )
    assert fields["option_advantage_mask"].tolist() == [1, 1, 0, 0]


def test_v39_terminal_failure_penalty_reaches_full_option_not_step_model() -> None:
    recorder = V39ReplayRecorder(
        V39ReplayConfig(
            seed=7,
            scenario_id="terminal_failure",
            curriculum_stage_id=0,
            icv_penetration=1.0,
            target_vehicles_per_hour=200.0,
        )
    )
    action = np.zeros(128, np.float32)
    mask = np.zeros(32, np.float32)
    mask[0] = 1.0
    recorder.append_decision(
        encoding=_encoding(0.0),
        raw_action=action,
        model_action=action,
        executed_action=action,
        active_slot_mask=mask,
        selected_slot_mask=np.zeros_like(mask),
        simulation_time=0.0,
        vehicle_states=(_state(20.0, 0.0),),
        service_age_by_vehicle={"icv": 31.0},
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        events=V39DecisionEvents(),
    )
    recorder.finalize(
        final_encoding=_encoding(1.0),
        final_states=(_state(20.0, 0.0),),
        final_simulation_time=0.2,
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        terminal_failure_code="deadlock",
    )

    row = recorder.rows[-1]
    assert row["terminal_policy_failure"] == 1
    assert np.isclose(float(row["reward"] - row["model_reward"]), -10.0)
    assert float(row["model_reward"]) > -1.0
    assert float(row["option_return_target"]) < -10.0


def test_v39_replay_penalizes_acceleration_jerk_and_icv_harsh_braking() -> None:
    recorder = V39ReplayRecorder(
        V39ReplayConfig(
            seed=7,
            scenario_id="icv_comfort",
            curriculum_stage_id=0,
            icv_penetration=1.0,
            target_vehicles_per_hour=200.0,
        )
    )
    action = np.zeros(128, np.float32)
    mask = np.zeros(32, np.float32)
    mask[0] = 1.0
    recorder.append_decision(
        encoding=_encoding(0.0),
        raw_action=action,
        model_action=action,
        executed_action=action,
        active_slot_mask=mask,
        selected_slot_mask=mask,
        simulation_time=0.0,
        vehicle_states=(_state(20.0, 10.0),),
        service_age_by_vehicle={"icv": 0.0},
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        events=V39DecisionEvents(),
    )
    recorder.finalize(
        final_encoding=_encoding(1.0),
        final_states=(_state(18.2, 9.1, acceleration=-4.5),),
        final_simulation_time=0.2,
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
    )

    row = recorder.rows[0]
    comfort_index = 4
    harsh_index = V39_COST_FIELDS.index("icv_harsh_deceleration")
    assert float(row["reward_components"][comfort_index]) < -1.0
    assert np.isclose(row["cost_vector"][harsh_index], 0.5)


def test_v39_replay_penalizes_actor_requested_slot_delay() -> None:
    def run(delay_fraction: float) -> float:
        recorder = V39ReplayRecorder(
            V39ReplayConfig(
                seed=7,
                scenario_id="slot_delay",
                curriculum_stage_id=0,
                icv_penetration=1.0,
                target_vehicles_per_hour=200.0,
            )
        )
        action = np.zeros(128, np.float32)
        action[:4] = (1.0, 0.5, delay_fraction, 0.0)
        mask = np.zeros(32, np.float32)
        mask[0] = 1.0
        recorder.append_decision(
            encoding=_encoding(0.0),
            raw_action=action,
            model_action=action,
            executed_action=action,
            active_slot_mask=mask,
            selected_slot_mask=mask,
            simulation_time=0.0,
            vehicle_states=(_state(20.0, 6.0),),
            service_age_by_vehicle={"icv": 0.0},
            passed_vehicle_ids=(),
            cumulative_collision_count=0,
            events=V39DecisionEvents(),
        )
        recorder.finalize(
            final_encoding=_encoding(1.0),
            final_states=(_state(18.8, 6.0),),
            final_simulation_time=0.2,
            passed_vehicle_ids=(),
            cumulative_collision_count=0,
        )
        return float(recorder.rows[0]["reward"])

    no_delay = run(0.0)
    delayed = run(1.0)
    assert delayed < no_delay
    assert np.isclose(delayed - no_delay, -1.5)


def test_v39_replay_exposes_hdv_queue_externality_to_actor_reward() -> None:
    def run(target_hdv_wait: float) -> np.ndarray:
        recorder = V39ReplayRecorder(
            V39ReplayConfig(
                seed=73,
                scenario_id="hdv_queue_externality",
                curriculum_stage_id=5,
                icv_penetration=0.1,
                target_vehicles_per_hour=1400.0,
            )
        )
        action = np.zeros(128, np.float32)
        mask = np.zeros(32, np.float32)
        mask[0] = 1.0
        source = (
            _state(20.0, 6.0),
            _state(
                2.0,
                0.0,
                vehicle_id="hdv",
                vehicle_type="HDV",
                waiting_time=10.0,
            ),
        )
        target = (
            _state(18.8, 6.0),
            _state(
                2.0,
                0.0,
                vehicle_id="hdv",
                vehicle_type="HDV",
                waiting_time=target_hdv_wait,
            ),
        )
        recorder.append_decision(
            encoding=_encoding(0.0),
            raw_action=action,
            model_action=action,
            executed_action=action,
            active_slot_mask=mask,
            selected_slot_mask=mask,
            simulation_time=0.0,
            vehicle_states=source,
            service_age_by_vehicle={"icv": 0.0},
            passed_vehicle_ids=(),
            cumulative_collision_count=0,
            events=V39DecisionEvents(),
        )
        recorder.finalize(
            final_encoding=_encoding(1.0),
            final_states=target,
            final_simulation_time=0.2,
            passed_vehicle_ids=(),
            cumulative_collision_count=0,
        )
        return recorder.rows[0]["reward_components"]

    shorter_queue = run(10.0)
    longer_queue = run(30.0)
    waiting_index = 3

    assert longer_queue[waiting_index] < shorter_queue[waiting_index]
    assert longer_queue.sum() < shorter_queue.sum()


def test_v39_emergency_braking_is_credited_to_committed_vehicle_option() -> None:
    recorder = V39ReplayRecorder(
        V39ReplayConfig(
            seed=7,
            scenario_id="vehicle_option_credit",
            curriculum_stage_id=0,
            icv_penetration=1.0,
            target_vehicles_per_hour=200.0,
        )
    )
    option = np.zeros(128, np.float32)
    option[:4] = (0.9, 0.5, 0.3, 0.8)
    active = np.zeros(32, np.float32)
    active[0] = 1.0
    inactive = np.zeros(32, np.float32)
    recorder.append_decision(
        encoding=_encoding(0.0),
        raw_action=option,
        model_action=option,
        executed_action=option,
        active_slot_mask=active,
        selected_slot_mask=active,
        simulation_time=0.0,
        vehicle_states=(_state(100.0, 13.89),),
        service_age_by_vehicle={"icv": 0.0},
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        events=V39DecisionEvents(),
    )
    for simulation_time, distance in ((0.2, 97.2), (0.4, 94.4)):
        recorder.append_decision(
            encoding=_encoding(simulation_time),
            raw_action=np.zeros_like(option),
            model_action=np.zeros_like(option),
            executed_action=np.zeros_like(option),
            active_slot_mask=inactive,
            selected_slot_mask=inactive,
            simulation_time=simulation_time,
            vehicle_states=(_state(distance, 13.89),),
            service_age_by_vehicle={"icv": simulation_time},
            passed_vehicle_ids=(),
            cumulative_collision_count=0,
            events=V39DecisionEvents(),
        )
    recorder.finalize(
        final_encoding=_encoding(0.6),
        final_states=(_state(91.6, 13.89),),
        final_simulation_time=0.6,
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        post_episode_safety_events=(
            {
                "measure": "trajectory_emergency_deceleration",
                "measure_time": 10.0,
                "icv_ids": ["icv"],
            },
        ),
    )

    harsh_index = V39_COST_FIELDS.index("icv_harsh_deceleration")
    assert recorder.rows[0]["cost_vector"][harsh_index] == 1.0
    assert recorder.rows[0]["reward"] < 0.0
    assert recorder.rows[0]["model_reward"] > recorder.rows[0]["reward"]
    assert recorder.rows[0]["option_return_target"] < 0.0
    assert recorder.rows[-1]["cost_vector"][harsh_index] == 0.0
    assert recorder.post_episode_option_credit_count == 1
    assert recorder.post_episode_fallback_credit_count == 0


def test_v39_hdv_emergency_braking_credits_hdv_disturbance_cost() -> None:
    recorder = V39ReplayRecorder(
        V39ReplayConfig(
            seed=7,
            scenario_id="typed_hdv_emergency_credit",
            curriculum_stage_id=3,
            icv_penetration=0.1,
            target_vehicles_per_hour=400.0,
        )
    )
    option = np.zeros(128, np.float32)
    option[:4] = (0.9, 0.5, 0.3, 0.8)
    active = np.zeros(32, np.float32)
    active[0] = 1.0
    recorder.append_decision(
        encoding=_encoding(0.0),
        raw_action=option,
        model_action=option,
        executed_action=option,
        active_slot_mask=active,
        selected_slot_mask=active,
        simulation_time=0.0,
        vehicle_states=(_state(100.0, 13.89),),
        service_age_by_vehicle={"icv": 0.0},
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        events=V39DecisionEvents(),
    )
    recorder.finalize(
        final_encoding=_encoding(0.2),
        final_states=(_state(97.2, 13.89),),
        final_simulation_time=0.2,
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        post_episode_safety_events=(
            {
                "measure": "emergency_braking",
                "measure_time": 10.0,
                "icv_ids": ["icv"],
                "cost_field": "hdv_disturbance",
            },
        ),
    )

    disturbance_index = V39_COST_FIELDS.index("hdv_disturbance")
    icv_braking_index = V39_COST_FIELDS.index("icv_harsh_deceleration")
    assert recorder.rows[0]["cost_vector"][disturbance_index] == 1.0
    assert recorder.rows[0]["cost_vector"][icv_braking_index] == 0.0
    assert recorder.post_episode_option_credit_count == 1


def _service_debt_component(
    *,
    active: bool,
    selected: bool,
    service_age: float = 100.0,
    passed: bool = False,
) -> float:
    recorder = V39ReplayRecorder(
        V39ReplayConfig(
            seed=7,
            scenario_id="continuous_service_debt",
            curriculum_stage_id=0,
            icv_penetration=1.0,
            target_vehicles_per_hour=200.0,
        )
    )
    action = np.zeros(128, np.float32)
    active_mask = np.zeros(32, np.float32)
    selected_mask = np.zeros(32, np.float32)
    active_mask[0] = float(active)
    selected_mask[0] = float(selected)
    recorder.append_decision(
        encoding=_encoding(0.0),
        raw_action=action,
        model_action=action,
        executed_action=action,
        active_slot_mask=active_mask,
        selected_slot_mask=selected_mask,
        simulation_time=0.0,
        vehicle_states=(_state(20.0, 0.0),),
        service_age_by_vehicle={"icv": service_age},
        passed_vehicle_ids=(),
        cumulative_collision_count=0,
        events=V39DecisionEvents(),
    )
    recorder.finalize(
        final_encoding=_encoding(1.0),
        final_states=() if passed else (_state(20.0, 0.0),),
        final_simulation_time=0.2,
        passed_vehicle_ids=("icv",) if passed else (),
        cumulative_collision_count=0,
    )
    return float(recorder.rows[0]["reward_components"][5])


def test_v39_service_debt_covers_selected_and_denied_active_icvs() -> None:
    selected = _service_debt_component(active=True, selected=True)
    denied = _service_debt_component(active=True, selected=False)

    assert np.isclose(selected, -0.5)
    assert np.isclose(denied, selected)
    assert _service_debt_component(active=False, selected=False) == 0.0


def test_v39_service_debt_has_grace_and_clears_on_passage() -> None:
    assert _service_debt_component(
        active=True,
        selected=True,
        service_age=3.0,
    ) == 0.0
    assert _service_debt_component(
        active=True,
        selected=True,
        passed=True,
    ) == 0.0


def test_v39_actor_sampler_guarantees_active_posterior_starts() -> None:
    masks = np.zeros((16, 32), np.float32)
    masks[2, 0] = 1.0
    masks[6, 0] = 1.0
    dataset = {
        "sequence_length": 4,
        "starts": {"validation": [0, 4, 8, 12]},
        "arrays": {"joint_action_mask": masks},
    }

    positions, active_fraction = stratified_v39_sequence_positions(
        dataset,
        split="validation",
        batch_size=4,
        posterior_starts_per_sequence=2,
        active_sequence_fraction=0.5,
        rng=np.random.default_rng(7),
    )

    starts = np.asarray(dataset["starts"]["validation"])[positions]
    active = masks[starts[:, None] + np.asarray((2, 3))].sum(axis=(1, 2)) > 0
    assert active_fraction == 0.5
    assert int(active.sum()) == 2


def test_v39_actor_sampler_guarantees_causal_advantage_posterior_starts() -> None:
    masks = np.zeros((24, 32), np.float32)
    advantages = np.zeros(24, np.float32)
    masks[[2, 6, 10, 14], 0] = 1.0
    advantages[[2, 10]] = 1.0
    dataset = {
        "sequence_length": 4,
        "starts": {"validation": [0, 4, 8, 12, 16, 20]},
        "arrays": {
            "joint_action_mask": masks,
            "option_advantage_mask": advantages,
        },
    }

    positions, active_fraction = stratified_v39_sequence_positions(
        dataset,
        split="validation",
        batch_size=4,
        posterior_starts_per_sequence=2,
        active_sequence_fraction=0.75,
        causal_advantage_sequence_fraction=0.5,
        rng=np.random.default_rng(11),
    )

    starts = np.asarray(dataset["starts"]["validation"])[positions]
    offsets = np.asarray((2, 3))
    active = masks[starts[:, None] + offsets].sum(axis=(1, 2)) > 0
    causal = advantages[starts[:, None] + offsets].sum(axis=1) > 0
    assert active_fraction == 0.75
    assert int(active.sum()) == 3
    assert int(causal.sum()) == 2


def test_v39_actor_sampler_balances_cooperative_countertrend_pairs() -> None:
    masks = np.zeros((24, 32), np.float32)
    advantages = np.zeros(24, np.float32)
    targets = np.zeros(24, np.float32)
    actions = np.zeros((24, 128), np.float32)
    references = np.zeros((24, 128), np.float32)
    masks[[2, 6, 10, 14], 0] = 1.0
    advantages[[2, 10]] = 1.0
    targets[[2, 10]] = 1.0
    actions[2, 3] = 0.8
    references[2, 3] = 0.1
    actions[10, 3] = 0.1
    references[10, 3] = 0.8
    dataset = {
        "sequence_length": 4,
        "starts": {"validation": [0, 4, 8, 12, 16, 20]},
        "arrays": {
            "joint_action_mask": masks,
            "joint_action": actions,
            "option_reference_action": references,
            "option_advantage_target": targets,
            "option_advantage_mask": advantages,
        },
    }

    positions, active_fraction = stratified_v39_sequence_positions(
        dataset,
        split="validation",
        batch_size=4,
        posterior_starts_per_sequence=2,
        active_sequence_fraction=0.75,
        causal_advantage_sequence_fraction=0.5,
        causal_countertrend_sequence_fraction=0.25,
        rng=np.random.default_rng(13),
    )

    selected_starts = np.asarray(dataset["starts"]["validation"])[positions]
    assert active_fraction == 0.75
    assert 0 in selected_starts
    assert 8 in selected_starts


def test_v39_actor_sampler_reuses_chunked_sequence_strata() -> None:
    masks = np.zeros((24, 32), np.float32)
    advantages = np.zeros(24, np.float32)
    targets = np.zeros(24, np.float32)
    actions = np.zeros((24, 128), np.float32)
    references = np.zeros((24, 128), np.float32)
    masks[[2, 6, 10, 14], 0] = 1.0
    advantages[[2, 10]] = 1.0
    targets[[2, 10]] = 1.0
    actions[2, 2] = 0.8
    references[2, 2] = 0.1
    dataset = {
        "sequence_length": 4,
        "starts": {"validation": [0, 4, 8, 12, 16, 20]},
        "arrays": {
            "joint_action_mask": masks,
            "joint_action": actions,
            "option_reference_action": references,
            "option_advantage_target": targets,
            "option_advantage_mask": advantages,
        },
    }
    strata = build_v39_sequence_sampling_strata(
        dataset,
        split="validation",
        posterior_starts_per_sequence=2,
        chunk_size=1,
    )
    for key in (
        "joint_action_mask",
        "joint_action",
        "option_reference_action",
        "option_advantage_target",
    ):
        del dataset["arrays"][key]

    positions, active_fraction = stratified_v39_sequence_positions(
        dataset,
        split="validation",
        batch_size=4,
        posterior_starts_per_sequence=2,
        active_sequence_fraction=0.75,
        causal_advantage_sequence_fraction=0.5,
        causal_countertrend_sequence_fraction=0.25,
        sampling_strata=strata,
        rng=np.random.default_rng(13),
    )

    assert active_fraction == 0.75
    assert int(strata.active_mask[positions].sum()) == 3
    assert int(strata.causal_advantage_mask[positions].sum()) == 2
    assert int(strata.countertrend_mask[positions].sum()) == 1
