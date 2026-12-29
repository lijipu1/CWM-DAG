from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import pickle
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from src.agents.roadside.actor_critic import guidance_vector
from src.agents.roadside.replay_builder import encode_observation
from src.agents.roadside.world_model import (
    RoadsideWorldModelConfig,
    make_official_roadside_world_model,
)
from src.agents.vehicle.dreamer_adapter.hierarchical_imagination import (
    conditioned_mlp_apply,
)
from src.agents.vehicle.dreamer_adapter.observation_adapter import (
    DreamerObservationAdapter,
)
from src.agents.vehicle.dreamer_adapter.world_model_single_batch import (
    DREAMER_ROOT,
    _make_vehicle_world_model,
)
from src.models.dreamerv3_vehicle import VehiclePolicyLogits
from src.models.reservation_risk_head import ReservationRiskHeadTrainer
from src.rl.vehicle_observation_builder import VehicleObservationBuilder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTROL_OBSERVATION_SCHEMA = "hierarchical_control_observation_v3_stopline_distance_50m"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _load_checked_pickle(
    directory: Path, *, hash_keys: Sequence[str] = ("checkpoint_sha256", "sha256")
) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = Path(directory)
    manifest = _read_json(directory / "manifest.json")
    checkpoint = directory / "checkpoint.pkl"
    digest = _sha256(checkpoint)
    expected = next((str(manifest[key]) for key in hash_keys if manifest.get(key)), "")
    if not expected or digest != expected:
        raise ValueError(f"Checkpoint hash mismatch: {directory}")
    with checkpoint.open("rb") as handle:
        payload = pickle.load(handle)
    return payload, manifest


class RoadsideActorPolicyBackend:
    """Inference-only adapter for the causal Roadside masked Actor checkpoint."""

    def __init__(self, checkpoint_dir: Path) -> None:
        import jax
        import jax.numpy as jnp

        payload, manifest = _load_checked_pickle(checkpoint_dir)
        phase_ids = tuple(str(value) for value in payload.get("phase_ids", ()))
        if not phase_ids or len(phase_ids) != int(
            payload["config"]["action_dimension"]
        ):
            raise ValueError("Roadside Actor phase semantics are missing or invalid.")
        dependencies = payload.get("dependencies", {})
        if (
            dependencies.get("posterior_action_semantics")
            != "previous_phase_action_t_minus_1"
        ):
            raise ValueError("Roadside Actor is not based on causal source latents.")
        self.jax, self.jnp = jax, jnp
        self.params = jax.tree.map(jnp.asarray, payload["actor_params"])
        self.phase_ids = phase_ids
        self.phase_index = {phase_id: index for index, phase_id in enumerate(phase_ids)}
        self.checkpoint_id = _sha256(Path(checkpoint_dir) / "checkpoint.pkl")
        self.control_approved = bool(manifest.get("approved_for_control", False))
        run_path = Path(checkpoint_dir).parent / "run_manifest.json"
        run = _read_json(run_path) if run_path.is_file() else {}
        self.shadow_approved = bool(
            run.get("eligible_for_control_review")
            and run.get("all_hard_errors_zero")
            and run.get("causal_source_latent")
        )

    def phase_scores(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[Any],
        guidance: Any,
    ) -> Mapping[str, float]:
        latent = self.jnp.asarray(np.asarray(rssm_latent, np.float32).reshape(1, -1))
        guide = self.jnp.asarray(guidance_vector(guidance).reshape(1, -1))
        value = self.jnp.concatenate([latent, guide], axis=-1)
        for index, layer in enumerate(self.params):
            value = value @ layer["weight"] + layer["bias"]
            if index < len(self.params) - 1:
                value = self.jax.nn.silu(value)
        logits = np.asarray(self.jax.device_get(value[0]), np.float32)
        result: dict[str, float] = {}
        for candidate in candidates:
            index = self.phase_index.get(candidate.phase_id)
            if index is None:
                raise ValueError(
                    f"Unknown phase for Roadside Actor: {candidate.phase_id}"
                )
            result[candidate.phase_id] = float(logits[index])
        return result


class ReservationActorPolicyBackend:
    """Inference-only adapter for the candidate-conditioned reservation Actor."""

    def __init__(self, checkpoint_dir: Path) -> None:
        import jax
        import jax.numpy as jnp

        from src.agents.roadside.reservation_actor_critic import (
            CHECKPOINT_SCHEMA,
            FEATURE_SCHEMA,
        )

        payload, manifest = _load_checked_pickle(checkpoint_dir)
        if (
            payload.get("schema_version") != CHECKPOINT_SCHEMA
            or manifest.get("schema_version") != CHECKPOINT_SCHEMA
            or payload.get("feature_schema") != FEATURE_SCHEMA
            or manifest.get("feature_schema") != FEATURE_SCHEMA
        ):
            raise ValueError("Reservation Actor checkpoint schema is incompatible.")
        dependencies = payload.get("dependencies", {})
        if dependencies.get("posterior_action_semantics") != (
            "previous_phase_action_t_minus_1"
        ):
            raise ValueError("Reservation Actor is not based on causal latents.")
        self.jax, self.jnp = jax, jnp
        self.params = jax.tree.map(jnp.asarray, payload["actor_params"])
        self.checkpoint_id = _sha256(Path(checkpoint_dir) / "checkpoint.pkl")
        self.control_approved = bool(manifest.get("approved_for_control", False))
        run_path = Path(checkpoint_dir).parent / "run_manifest.json"
        run = _read_json(run_path) if run_path.is_file() else {}
        self.shadow_approved = bool(
            run.get("eligible_for_control_review")
            and run.get("all_hard_errors_zero")
            and run.get("causal_source_latent")
        )

    def reservation_scores(
        self,
        *,
        rssm_latent: np.ndarray,
        candidates: Sequence[Any],
        guidance: Any,
    ) -> Mapping[str, float]:
        if not candidates or any(not candidate.feasible for candidate in candidates):
            raise ValueError("Reservation Actor only scores feasible candidates.")
        state = np.concatenate(
            [
                np.asarray(rssm_latent, np.float32).reshape(-1),
                guidance_vector(guidance),
            ]
        )
        features = np.asarray(
            [candidate.feature_vector for candidate in candidates], np.float32
        )
        state_rows = np.broadcast_to(state, (len(candidates), state.size))
        value = self.jnp.asarray(
            np.concatenate([state_rows, features], axis=-1), self.jnp.float32
        )
        for index, layer in enumerate(self.params):
            value = value @ layer["weight"] + layer["bias"]
            if index < len(self.params) - 1:
                value = self.jax.nn.silu(value)
        logits = np.asarray(self.jax.device_get(value[:, 0]), np.float32)
        if not np.isfinite(logits).all():
            raise ValueError("Reservation Actor returned non-finite logits.")
        return {
            candidate.candidate_id: float(logit)
            for candidate, logit in zip(candidates, logits)
        }


class VehicleActorPolicyBackend:
    """Inference-only adapter for the Roadside-conditioned tactical/motion Actors."""

    roadside_latent_conditioned = True

    def __init__(self, checkpoint_dir: Path) -> None:
        import jax
        import jax.numpy as jnp

        payload, manifest = _load_checked_pickle(checkpoint_dir)
        params = payload.get("params", {})
        required = {
            "tactical",
            "motion",
            "context_conditioning",
            "roadside_context_normalization",
        }
        if not bool(payload.get("roadside_latent_conditioned")) or not required <= set(
            params
        ):
            raise ValueError(
                "Vehicle Actor checkpoint is not Roadside-latent conditioned."
            )
        if not bool(manifest.get("roadside_latent_conditioned")):
            raise ValueError(
                "Vehicle Actor manifest does not attest Roadside conditioning."
            )
        self.jax, self.jnp = jax, jnp
        self.params = jax.tree.map(jnp.asarray, {key: params[key] for key in required})
        self.checkpoint_id = _sha256(Path(checkpoint_dir) / "checkpoint.pkl")

    def logits(
        self, vehicle_latent: np.ndarray, roadside_latent_context: np.ndarray
    ) -> VehiclePolicyLogits:
        vehicle = self.jnp.asarray(
            np.asarray(vehicle_latent, np.float32).reshape(1, -1)
        )
        roadside = self.jnp.asarray(
            np.asarray(roadside_latent_context, np.float32).reshape(1, -1)
        )
        common = dict(
            vehicle_latent=vehicle,
            roadside_latent=roadside,
            conditioning_params=self.params["context_conditioning"],
            normalization=self.params["roadside_context_normalization"],
            jax=self.jax,
            jnp=self.jnp,
        )
        tactical = conditioned_mlp_apply(
            self.params["tactical"], actor_name="tactical", **common
        )
        motion = conditioned_mlp_apply(
            self.params["motion"], actor_name="motion", **common
        )
        return VehiclePolicyLogits(
            np.asarray(self.jax.device_get(tactical[0]), np.float32),
            np.asarray(self.jax.device_get(motion[0]), np.float32),
        )


class _OfficialRSSMUpdater:
    def __init__(
        self,
        *,
        kind: str,
        checkpoint_dir: Path,
        allow_unapproved_development_checkpoint: bool = False,
    ) -> None:
        import elements
        import jax
        import jax.numpy as jnp
        import ninjax as nj

        if str(DREAMER_ROOT) not in sys.path:
            sys.path.insert(0, str(DREAMER_ROOT))
        import embodied
        import embodied.jax.nets as dreamer_nets
        from dreamerv3 import rssm

        dreamer_nets.COMPUTE_DTYPE = jnp.float32
        payload, manifest = _load_checked_pickle(checkpoint_dir)
        if kind == "roadside":
            if not manifest.get("approved_for_downstream") and not (
                allow_unapproved_development_checkpoint
            ):
                raise ValueError(
                    "Roadside world model is not approved for downstream use."
                )
            config_data = dict(payload["config"])
            config = RoadsideWorldModelConfig(**config_data)
            model = make_official_roadside_world_model(
                config, elements=elements, embodied=embodied, rssm=rssm, jnp=jnp
            )
            action_key = config.action_key
            observation_dimension = config.observation_dimension
            action_dimension = config.action_dimension
        elif kind == "vehicle":
            config = payload["config"]
            model = _make_vehicle_world_model(config, elements, embodied, rssm, jnp)
            action_key = "vehicle_action"
            observation_dimension = int(config["observation"]["value_dim"])
            action_dimension = 13
        else:
            raise ValueError(f"Unknown RSSM kind: {kind}")
        self.kind = kind
        self.jax, self.jnp, self.nj = jax, jnp, nj
        self.model = model
        self.params = jax.tree.map(jnp.asarray, payload["params"])
        self.action_key = action_key
        self.observation_dimension = observation_dimension
        self.action_dimension = action_dimension
        self.latent_dimension = 1536
        self.checkpoint_id = _sha256(Path(checkpoint_dir) / "checkpoint.pkl")
        self.unapproved_development_checkpoint = bool(
            kind == "roadside"
            and not manifest.get("approved_for_downstream")
            and allow_unapproved_development_checkpoint
        )
        self.enc_carry: Any | None = None
        self.dyn_carry: Any | None = None

        def initialize(batch_size: int):
            return model.enc.initial(batch_size), model.dyn.initial(batch_size)

        def update(
            enc_carry: Any,
            dyn_carry: Any,
            observation: Any,
            mask: Any,
            action: Any,
            reset: Any,
        ):
            obs = {"value": observation[:, None], "valid_mask": mask[:, None]}
            act = {action_key: action[:, None]}
            reset = reset[:, None]
            enc_carry, _, tokens = model.enc(enc_carry, obs, reset, False)
            dyn_carry, _, _features = model.dyn.observe(
                dyn_carry, tokens, act, reset, False
            )
            return enc_carry, dyn_carry, model.feat2tensor(dyn_carry)

        self._initialize = initialize
        self._update = update
        self._pure_initialize = nj.pure(initialize)
        self._pure_update = jax.jit(nj.pure(update))

    def fork(
        self,
        *,
        preserve_carry: bool = False,
    ) -> "_OfficialRSSMUpdater":
        """Create an independent updater while sharing immutable parameters."""

        other = object.__new__(_OfficialRSSMUpdater)
        for name in (
            "kind",
            "jax",
            "jnp",
            "nj",
            "model",
            "params",
            "action_key",
            "observation_dimension",
            "action_dimension",
            "latent_dimension",
            "checkpoint_id",
            "_initialize",
            "_update",
            "_pure_initialize",
            "_pure_update",
        ):
            setattr(other, name, getattr(self, name))
        # JAX arrays and pytrees are immutable. Sharing the current values is
        # safe because each updater replaces, rather than mutates, its carries.
        other.enc_carry = self.enc_carry if preserve_carry else None
        other.dyn_carry = self.dyn_carry if preserve_carry else None
        return other

    def reset(self) -> None:
        self.enc_carry = None
        self.dyn_carry = None

    def step(
        self,
        observation: np.ndarray,
        mask: np.ndarray,
        action: np.ndarray,
        *,
        is_first: bool,
    ) -> np.ndarray:
        observation = np.asarray(observation, np.float32).reshape(1, -1)
        mask = np.asarray(mask, np.float32).reshape(1, -1)
        action = np.asarray(action, np.float32).reshape(1, -1)
        if (
            observation.shape[-1] != self.observation_dimension
            or mask.shape != observation.shape
        ):
            raise ValueError(f"{self.kind} online observation has invalid shape.")
        if action.shape[-1] != self.action_dimension:
            raise ValueError(f"{self.kind} online action has invalid shape.")
        if (
            not np.isfinite(observation).all()
            or not np.isfinite(mask).all()
            or not np.isfinite(action).all()
        ):
            raise ValueError(f"{self.kind} online RSSM input is non-finite.")
        if self.enc_carry is None or self.dyn_carry is None:
            _, carries = self._pure_initialize(self.params, 1, seed=0)
            self.enc_carry, self.dyn_carry = carries
            is_first = True
        _, result = self._pure_update(
            self.params,
            self.enc_carry,
            self.dyn_carry,
            self.jnp.asarray(observation),
            self.jnp.asarray(mask),
            self.jnp.asarray(action),
            self.jnp.asarray([is_first]),
            seed=0,
        )
        self.enc_carry, self.dyn_carry, latent = result
        value = np.asarray(self.jax.device_get(latent), np.float32).reshape(-1)
        if value.shape != (self.latent_dimension,) or not np.isfinite(value).all():
            raise RuntimeError(f"{self.kind} online RSSM emitted an invalid latent.")
        return value


@dataclass
class _VehicleRuntimeState:
    updater: _OfficialRSSMUpdater
    last_time: float
    previous_action: np.ndarray
    previous_tactical: str = ""
    previous_motion: str = ""


class StatefulDreamerLatentProvider:
    """Causal online posterior provider with one RSSM carry per controlled stream."""

    def __init__(
        self,
        *,
        roadside_world_model_checkpoint: Path,
        vehicle_world_model_checkpoint: Path,
        roadside_replay_manifest: Path,
        movement_map: dict[str, Any],
        conflict_matrix: dict[str, Any],
        traffic_level: str,
        icv_penetration: float,
        scene_provider: Any | None = None,
        maximum_roadside_context_age: float = 1.0,
    ) -> None:
        replay = _read_json(roadside_replay_manifest)
        if replay.get("schema_version") != "roadside_replay_v2":
            raise ValueError("Stateful provider requires causal Roadside Replay V2.")
        phase_ids = tuple(str(value) for value in replay["phase_ids"])
        self.phase_ids = phase_ids
        self.phase_index = {phase_id: index for index, phase_id in enumerate(phase_ids)}
        self.traffic_index = {"low": 0, "medium": 1, "high": 2}.get(traffic_level)
        if self.traffic_index is None:
            raise ValueError(f"Unsupported formal traffic level: {traffic_level}")
        if not 0.0 <= icv_penetration <= 1.0 or maximum_roadside_context_age <= 0.0:
            raise ValueError("Runtime penetration/context age is invalid.")
        self.icv_penetration = float(icv_penetration)
        self.maximum_roadside_context_age = float(maximum_roadside_context_age)
        self.roadside_updater = _OfficialRSSMUpdater(
            kind="roadside", checkpoint_dir=roadside_world_model_checkpoint
        )
        self.vehicle_updater_template = _OfficialRSSMUpdater(
            kind="vehicle", checkpoint_dir=vehicle_world_model_checkpoint
        )
        self.observation_adapter = DreamerObservationAdapter()
        self.observation_builder = VehicleObservationBuilder(
            movement_map, conflict_matrix, control_zone_distance=50.0
        )
        self.scene_provider = scene_provider
        self.vehicle_states: dict[str, _VehicleRuntimeState] = {}
        self.latest_roadside_latent: np.ndarray | None = None
        self.latest_roadside_time: float | None = None
        self.last_roadside_time: float | None = None

    def reset(self) -> None:
        self.roadside_updater.reset()
        self.vehicle_states.clear()
        self.observation_builder.previous_tactical.clear()
        self.observation_builder.previous_motion.clear()
        self.latest_roadside_latent = None
        self.latest_roadside_time = None
        self.last_roadside_time = None
        if self.scene_provider is not None:
            self.scene_provider.update(())

    def roadside_latent(self, context: Any) -> np.ndarray:
        now = float(context.simulation_time)
        if (
            self.last_roadside_time is not None
            and now <= self.last_roadside_time + 1e-9
        ):
            raise ValueError("Roadside runtime time must be strictly increasing.")
        states = tuple(context.vehicle_states)
        candidate_mask = np.zeros(len(self.phase_ids), np.float32)
        for candidate in context.candidates:
            if candidate.feasible and candidate.phase_id in self.phase_index:
                candidate_mask[self.phase_index[candidate.phase_id]] = 1.0
        if context.rule_selected_phase_id in self.phase_index:
            candidate_mask[self.phase_index[context.rule_selected_phase_id]] = 1.0
        current_phase = context.current_phase_id or "phase_clearance"
        observation = encode_observation(
            vehicle_rows=(state.to_row() for state in states),
            global_row={
                "icv_count": sum(state.vehicle_type == "ICV" for state in states),
                "hdv_count": sum(state.vehicle_type == "HDV" for state in states),
                "network_vehicle_count": len(states),
                "inside_target_junction_count": sum(
                    state.inside_target_junction for state in states
                ),
            },
            previous_phase_id=current_phase,
            candidate_mask=candidate_mask,
            phase_index=self.phase_index,
            traffic_index=self.traffic_index,
            icv_penetration=self.icv_penetration,
        )
        previous_action = np.zeros(len(self.phase_ids), np.float32)
        previous_action[
            self.phase_index.get(current_phase, self.phase_index["phase_clearance"])
        ] = 1.0
        latent = self.roadside_updater.step(
            observation,
            np.ones_like(observation),
            previous_action,
            is_first=self.last_roadside_time is None,
        )
        self.latest_roadside_latent = latent
        self.latest_roadside_time = now
        self.last_roadside_time = now
        if self.scene_provider is not None:
            self.scene_provider.update(states)
        return latent.copy()

    def vehicle_latents(self, context: Any) -> tuple[np.ndarray, np.ndarray]:
        now = float(context.simulation_time)
        if self.latest_roadside_latent is None or self.latest_roadside_time is None:
            raise RuntimeError("Vehicle Actor has no causal Roadside latent context.")
        age = now - self.latest_roadside_time
        if age < -1e-9 or age > self.maximum_roadside_context_age + 1e-9:
            raise RuntimeError(
                f"Roadside latent context is stale or from the future: age={age}"
            )
        vehicle_id = context.state.vehicle_id
        state = self.vehicle_states.get(vehicle_id)
        if state is None:
            state = _VehicleRuntimeState(
                updater=self.vehicle_updater_template.fork(),
                last_time=-1.0,
                previous_action=_wait_action(),
            )
            self.vehicle_states[vehicle_id] = state
        elif now <= state.last_time + 1e-9:
            raise ValueError(f"Vehicle runtime time must increase for {vehicle_id}.")
        self.observation_builder.previous_tactical[vehicle_id] = state.previous_tactical
        self.observation_builder.previous_motion[vehicle_id] = state.previous_motion
        grant = context.grant
        control_row = {
            "movement_id": context.state.movement_id,
            "control_mode": context.rule_control_mode,
            "grant_valid": bool(
                context.execution_right or (grant and grant.valid_at(now))
            ),
            "grant_id": grant.grant_id if grant else "",
            "grant_remaining_time": max(0.0, grant.valid_until - now)
            if grant
            else None,
            "grant_age": max(0.0, now - grant.issued_time) if grant else None,
        }
        current_rows = [item.to_row() for item in context.current_states]
        leader = (
            {
                "leader_id": context.leader_id,
                "leader_gap": context.leader_gap,
                "leader_speed": context.leader_speed,
            }
            if context.leader_id
            else None
        )
        observation = self.observation_builder.build_from_current_state(
            ego={**context.state.to_row(), "source": "libsumo"},
            current_states=current_rows,
            control_row=control_row,
            phase_row={"current_phase_age": context.current_phase_age},
            leader=leader,
            simulation_time=now,
        )
        encoded = np.asarray(
            observation.to_array(include_mask=True, normalized=True), np.float32
        )
        values, mask = self.observation_adapter.split(encoded)
        latent = state.updater.step(
            values,
            mask,
            state.previous_action,
            is_first=state.last_time < 0.0,
        )
        state.last_time = now
        return latent, self.latest_roadside_latent.copy()

    def record_vehicle_action(self, context: Any, decision: Any) -> None:
        state = self.vehicle_states.get(context.state.vehicle_id)
        if state is None:
            return
        mode = str(decision.executed_control_mode)
        if mode == "SUMO_WAIT":
            tactical, motion = "WAIT", ""
        else:
            tactical = "ENTER"
            motion = str(decision.executed_motion_action or "KEEP")
        state.previous_tactical = tactical
        state.previous_motion = motion
        state.previous_action = _vehicle_action(
            tactical=tactical,
            motion=motion,
            control_mode=mode,
            safety_allowed=bool(
                decision.shadow_safety_decision is None
                or not decision.shadow_safety_decision.fallback_required
            ),
        )


def _wait_action() -> np.ndarray:
    return _vehicle_action(
        tactical="WAIT", motion="", control_mode="SUMO_WAIT", safety_allowed=False
    )


def _vehicle_action(
    *, tactical: str, motion: str, control_mode: str, safety_allowed: bool
) -> np.ndarray:
    tactical_values = [float(tactical == value) for value in ("WAIT", "ENTER")]
    enter = tactical == "ENTER"
    motion_values = [
        float(enter and motion == value)
        for value in ("ACCELERATE", "KEEP", "DECELERATE", "STOP")
    ]
    motion_mask = [float(enter)] * 4
    if control_mode == "DREAMER_ENTER":
        control_mode = "RULE_ENTER"
    if control_mode not in {"SUMO_WAIT", "RULE_ENTER"}:
        control_mode = "SUMO_WAIT"
    control_values = [
        float(control_mode == value) for value in ("SUMO_WAIT", "RULE_ENTER")
    ]
    value = np.asarray(
        [
            *tactical_values,
            *motion_values,
            *motion_mask,
            *control_values,
            float(safety_allowed),
        ],
        np.float32,
    )
    if value.shape != (13,):
        raise AssertionError("Vehicle action encoding must have 13 dimensions.")
    return value


def junction_center(net_file: Path, junction_id: str) -> tuple[float, float]:
    for _event, element in ET.iterparse(Path(net_file), events=("end",)):
        if element.tag == "junction" and element.attrib.get("id") == str(junction_id):
            return float(element.attrib["x"]), float(element.attrib["y"])
        element.clear()
    raise ValueError(f"SUMO network has no junction {junction_id}.")


def build_shadow_runtime(
    *,
    output_dir: Path,
    movement_map: dict[str, Any],
    conflict_matrix: dict[str, Any],
    phase_library: dict[str, Any],
    rule_config: dict[str, Any],
    traffic_level: str,
    icv_penetration: float,
    junction_center_xy: tuple[float, float],
    roadside_replay_manifest: Path,
    roadside_world_model_checkpoint: Path,
    vehicle_world_model_checkpoint: Path,
    diffusion_checkpoint: Path,
    roadside_actor_checkpoint: Path,
    vehicle_actor_checkpoint: Path,
    reservation_diffusion_checkpoint: Path | None = None,
    reservation_actor_checkpoint: Path | None = None,
    guidance_provider: Any | None = None,
    seed: int = 7,
    _online_gate: Mapping[str, Any] | None = None,
) -> Any:
    """Build SUMO shadow inference, or reviewed online inference for the canary wrapper."""

    from src.control.hierarchical_controller import (
        HierarchicalControlMode,
        HierarchicalControlOverlay,
    )
    from src.control.hierarchical_runtime import DreamerHierarchicalRuntime
    from src.control.safety_gate import SafetyGate, SafetyGateConfig
    from src.env.safety_checker import HierarchicalSafetyChecker
    from src.models.diffusion_jax import JAXNoisePredictor
    from src.models.diffusion_wm import (
        CurrentTrafficSceneProvider,
        DiffusionConditionGuard,
        DiffusionConfig,
        DiffusionPhaseRiskBackend,
        DiffusionReservationRiskBackend,
        ProbabilityCalibrator,
    )
    from src.models.dreamerv3_rs import (
        DreamerV3ReservationAgent,
        DreamerV3RoadsideAgent,
    )
    from src.models.dreamerv3_vehicle import DreamerV3VehicleAgent
    from src.phase.candidate_generator import CandidateGenerator
    from src.phase.virtual_phase import VirtualPhaseGenerator

    diffusion_manifest = _read_json(Path(diffusion_checkpoint) / "manifest.json")
    if not diffusion_manifest.get("approved_for_control"):
        raise ValueError("Diffusion checkpoint is not control-approved.")
    diffusion_model_config = diffusion_manifest["config"]
    approved_collision_threshold = float(
        diffusion_manifest.get("validation_summary", {}).get("decision_threshold", 0.05)
    )
    if not 0.0 < approved_collision_threshold < 1.0:
        raise ValueError("Diffusion approval has an invalid operating threshold.")
    runtime_diffusion_config = DiffusionConfig(
        horizon=int(diffusion_model_config["horizon"]),
        samples=32,
        diffusion_steps=int(diffusion_model_config["diffusion_steps"]),
        maximum_agents=int(diffusion_model_config["maximum_agents"]),
        trajectory_dimensions=int(diffusion_model_config["trajectory_dimensions"]),
        beta_start=float(diffusion_model_config["beta_start"]),
        beta_end=float(diffusion_model_config["beta_end"]),
        trajectory_position_semantics=str(
            diffusion_model_config.get(
                "trajectory_position_semantics", "absolute_normalized_junction"
            )
        ),
    )
    scene_provider = CurrentTrafficSceneProvider(
        conflict_matrix,
        maximum_agents=runtime_diffusion_config.maximum_agents,
        junction_center=junction_center_xy,
    )
    predictor = JAXNoisePredictor(Path(diffusion_checkpoint))
    phase_records = {str(item["phase_id"]): item for item in phase_library["phases"]}
    replay = _read_json(roadside_replay_manifest)
    phase_ids = tuple(str(value) for value in replay["phase_ids"])
    risk_backend = DiffusionPhaseRiskBackend(
        predictor=predictor,
        config=runtime_diffusion_config,
        scene_provider=scene_provider,
        phase_library=phase_records,
        phase_ids=phase_ids,
        guard=DiffusionConditionGuard.load(
            Path(diffusion_checkpoint) / "condition_guard.npz"
        ),
        probability_calibrator=ProbabilityCalibrator.load(
            Path(diffusion_checkpoint) / "probability_calibrator.json"
        ),
    )
    safety_checker = HierarchicalSafetyChecker(
        SafetyGate(SafetyGateConfig.from_rule_config(rule_config)),
        maximum_phase_collision_probability=approved_collision_threshold,
        require_diffusion_risk=True,
    )
    candidate_generator = CandidateGenerator(
        conflict_matrix,
        block_hdv_immediate_conflicts=bool(
            rule_config.get("integration", {}).get(
                "block_hdv_immediate_conflicts_in_candidates", True
            )
        ),
    )
    online = _online_gate is not None
    roadside_agent = DreamerV3RoadsideAgent(
        phase_generator=VirtualPhaseGenerator(candidate_generator, phase_library),
        safety_checker=safety_checker,
        risk_backend=risk_backend,
        policy=RoadsideActorPolicyBackend(Path(roadside_actor_checkpoint)),
        allow_shadow_checkpoint=not online,
        maximum_risk_candidates=8,
    )
    vehicle_agent = DreamerV3VehicleAgent(
        VehicleActorPolicyBackend(Path(vehicle_actor_checkpoint)),
        seed=seed,
        minimum_wait_probability=float(
            (_online_gate or {}).get("vehicle_minimum_wait_probability", 0.5)
        ),
    )
    provider = StatefulDreamerLatentProvider(
        roadside_world_model_checkpoint=Path(roadside_world_model_checkpoint),
        vehicle_world_model_checkpoint=Path(vehicle_world_model_checkpoint),
        roadside_replay_manifest=Path(roadside_replay_manifest),
        movement_map=movement_map,
        conflict_matrix=conflict_matrix,
        traffic_level=traffic_level,
        icv_penetration=icv_penetration,
        scene_provider=scene_provider,
    )
    if (reservation_diffusion_checkpoint is None) != (
        reservation_actor_checkpoint is None
    ):
        raise ValueError(
            "Reservation runtime requires both Diffusion and Actor checkpoints."
        )
    reservation_agent = None
    if reservation_diffusion_checkpoint is not None:
        reservation_manifest = _read_json(
            Path(reservation_diffusion_checkpoint) / "manifest.json"
        )
        if not reservation_manifest.get("approved_for_control"):
            raise ValueError(
                "Reservation Diffusion checkpoint is not control-approved."
            )
        condition_schema = reservation_manifest.get("validation_summary", {}).get(
            "control_plan_condition_schema", ""
        )
        supported_reservation_schemas = {
            "reservation_plan_v2_64d_plus_agent_assigned_window_v3_23d",
        }
        if (
            "reservation_movement_time_buckets" not in str(condition_schema)
            and str(condition_schema) not in supported_reservation_schemas
        ):
            raise ValueError(
                "Reservation Diffusion checkpoint lacks the plan-timeline contract."
            )
        reservation_model_config = reservation_manifest["config"]
        reservation_runtime_config = DiffusionConfig(
            horizon=int(reservation_model_config["horizon"]),
            samples=32,
            diffusion_steps=int(reservation_model_config["diffusion_steps"]),
            maximum_agents=int(reservation_model_config["maximum_agents"]),
            trajectory_dimensions=int(
                reservation_model_config["trajectory_dimensions"]
            ),
            beta_start=float(reservation_model_config["beta_start"]),
            beta_end=float(reservation_model_config["beta_end"]),
            trajectory_position_semantics=str(
                reservation_model_config.get(
                    "trajectory_position_semantics",
                    "absolute_normalized_junction",
                )
            ),
        )
        reservation_threshold = float(
            reservation_manifest.get("validation_summary", {}).get(
                "decision_threshold", 0.05
            )
        )
        risk_head = None
        if reservation_manifest.get("risk_head_checkpoint_path"):
            risk_head_path = Path(reservation_diffusion_checkpoint) / str(
                reservation_manifest["risk_head_checkpoint_path"]
            )
            risk_head = ReservationRiskHeadTrainer.restore(risk_head_path)
        if (
            reservation_manifest.get("validation_summary", {}).get(
                "risk_probability_source"
            )
            == "diffusion_supervised_critical_conflict_head"
            and risk_head is None
        ):
            raise ValueError(
                "Approved supervised reservation risk head is absent at runtime."
            )
        reservation_risk = DiffusionReservationRiskBackend(
            predictor=JAXNoisePredictor(Path(reservation_diffusion_checkpoint)),
            config=reservation_runtime_config,
            scene_provider=scene_provider,
            guard=DiffusionConditionGuard.load(
                Path(reservation_diffusion_checkpoint) / "condition_guard.npz"
            ),
            planning_horizon_seconds=float(
                rule_config["coordination"]["planning_horizon_seconds"]
            ),
            probability_calibrator=ProbabilityCalibrator.load(
                Path(reservation_diffusion_checkpoint) / "probability_calibrator.json"
            ),
            risk_head=risk_head,
            condition_audit_path=(
                Path(output_dir) / "reservation_diffusion_conditions.npz"
            ),
        )
        reservation_agent = DreamerV3ReservationAgent(
            risk_backend=reservation_risk,
            policy=ReservationActorPolicyBackend(Path(reservation_actor_checkpoint)),
            maximum_collision_probability=reservation_threshold,
            minimum_alternative_score_margin=float(
                (_online_gate or {}).get(
                    "reservation_minimum_alternative_score_margin", 0.0
                )
            ),
            allow_shadow_checkpoint=not online,
        )
    overlay = HierarchicalControlOverlay(
        mode=(
            HierarchicalControlMode.ONLINE if online else HierarchicalControlMode.SHADOW
        ),
        output_dir=Path(output_dir),
        roadside_agent=roadside_agent,
        vehicle_agent=vehicle_agent,
        safety_checker=safety_checker,
        online_gate=_online_gate,
    )
    return DreamerHierarchicalRuntime(
        overlay=overlay,
        latent_provider=provider,
        guidance_provider=guidance_provider,
        reservation_agent=reservation_agent,
        seed=seed,
    )


def build_online_runtime(*, online_gate: Mapping[str, Any], **kwargs: Any) -> Any:
    """Build a hard-gated online canary runtime; direct SUMO calls remain in RuleController."""

    if not bool(online_gate.get("ready_for_online_control")):
        raise ValueError(
            "Online runtime requires an explicit ready_for_online_control gate."
        )
    if online_gate.get("control_observation_schema") != CONTROL_OBSERVATION_SCHEMA:
        raise ValueError(
            "Online checkpoint gate is stale for the 50 m stop-line-distance control contract."
        )
    return build_shadow_runtime(_online_gate=online_gate, **kwargs)
