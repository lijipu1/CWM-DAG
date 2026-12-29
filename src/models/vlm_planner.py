from __future__ import annotations

from dataclasses import dataclass, field
import base64
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from src.env.bev_renderer import encode_png_rgb


@dataclass(frozen=True)
class GuidanceBounds:
    minimum_ttc_delta: tuple[float, float] = (0.0, 1.5)
    minimum_pet_delta: tuple[float, float] = (0.0, 1.0)
    collision_threshold_multiplier: tuple[float, float] = (0.5, 1.0)
    reward_multiplier: tuple[float, float] = (0.8, 1.2)


@dataclass(frozen=True)
class VLMGuidance:
    minimum_ttc_delta: float = 0.0
    minimum_pet_delta: float = 0.0
    collision_threshold_multiplier: float = 1.0
    reward_multipliers: Mapping[str, float] = field(default_factory=dict)
    hazard_codes: tuple[str, ...] = ()
    confidence: float = 0.0
    source: str = "baseline"
    applicable_from_episode: int = 0


@dataclass(frozen=True)
class VLMDecision:
    guidance: VLMGuidance
    queried: bool
    accepted: bool
    reason_codes: tuple[str, ...]
    simulation_time: float
    diagnostic: Mapping[str, Any] = field(default_factory=dict)


class VLMProvider(Protocol):
    def infer(
        self, *, bev: Any, prompt: Mapping[str, Any]
    ) -> Mapping[str, Any] | str: ...


class StructuredVLMPlanner:
    """Low-frequency, bounded VLM guidance with episode-boundary application."""

    _ALLOWED_KEYS = {
        "minimum_ttc_delta",
        "minimum_pet_delta",
        "collision_threshold_multiplier",
        "reward_multipliers",
        "hazard_codes",
        "confidence",
    }

    def __init__(
        self,
        provider: VLMProvider,
        *,
        frequency_hz: float | None = 0.5,
        bounds: GuidanceBounds | None = None,
        reward_keys: Sequence[str] = (),
        hazard_code_vocabulary: Sequence[str] = (),
    ) -> None:
        if frequency_hz is not None and (frequency_hz <= 0.0 or frequency_hz > 1.0):
            raise ValueError(
                "VLM frequency_hz must be in (0, 1], or None for event-only."
            )
        self.provider = provider
        self.period_seconds = math.inf if frequency_hz is None else 1.0 / frequency_hz
        self.bounds = bounds or GuidanceBounds()
        self.reward_keys = frozenset(reward_keys)
        self.hazard_code_vocabulary = tuple(
            sorted(set(str(code) for code in hazard_code_vocabulary))
        )
        self.last_query_time = -math.inf
        self.last_event_codes: tuple[str, ...] = ()
        self.last_decision = VLMDecision(
            VLMGuidance(), False, True, ("initial_baseline",), 0.0
        )

    def reset_episode_clock(self) -> None:
        self.last_query_time = -math.inf
        self.last_event_codes = ()

    def evaluate(
        self,
        *,
        simulation_time: float,
        current_episode: int,
        bev: Any,
        structured_scene: Mapping[str, Any],
        event_codes: Sequence[str] = (),
    ) -> VLMDecision:
        normalized_events = tuple(sorted(set(str(code) for code in event_codes)))
        event_triggered = normalized_events != self.last_event_codes
        due = bool(
            not math.isfinite(self.last_query_time)
            or (
                math.isfinite(self.period_seconds)
                and simulation_time - self.last_query_time >= self.period_seconds - 1e-9
            )
        )
        if not due and not event_triggered:
            return VLMDecision(
                self.last_decision.guidance,
                False,
                self.last_decision.accepted,
                ("cadence_not_due",),
                simulation_time,
            )
        prompt = {
            "schema": "vehicle_vlm_guidance_v1",
            "scene": dict(structured_scene),
            "allowed_hazard_codes": list(self.hazard_code_vocabulary),
            "allowed_reward_multiplier_keys": sorted(self.reward_keys),
            "hazard_code_definitions": {
                "LOW_FRICTION_WEATHER": "road or vehicle dynamics indicate reduced acceleration and braking capability",
                "CONFLICT_ZONE_OBSTACLE": "a stationary or disabled object occupies the intersection conflict zone",
                "EMERGENCY_VEHICLE_PRIORITY": "an ambulance or emergency response vehicle requires statutory priority",
            },
            "classification_rules": [
                "When scene_change_active is false and no hazard observable is present, hazard_codes must be empty.",
                "Select LOW_FRICTION_WEATHER only when road_surface reports reduced dynamics.",
                "Select CONFLICT_ZONE_OBSTACLE only when stationary_conflict_zone_vehicle.present is true.",
                "Select EMERGENCY_VEHICLE_PRIORITY only when priority_vehicle.present and statutory_priority_required are true.",
                "Do not select a hazard whose matching observable is absent or false.",
            ],
            "numeric_bounds": {
                "minimum_ttc_delta": list(self.bounds.minimum_ttc_delta),
                "minimum_pet_delta": list(self.bounds.minimum_pet_delta),
                "collision_threshold_multiplier": list(
                    self.bounds.collision_threshold_multiplier
                ),
                "reward_multiplier": list(self.bounds.reward_multiplier),
                "confidence": [0.0, 1.0],
            },
            "required_output_fields": sorted(self._ALLOWED_KEYS),
            "valid_output_shape": {
                "minimum_ttc_delta": 0.0,
                "minimum_pet_delta": 0.0,
                "collision_threshold_multiplier": 1.0,
                "reward_multipliers": {},
                "hazard_codes": [],
                "confidence": 0.0,
            },
        }
        self.last_query_time = simulation_time
        self.last_event_codes = normalized_events
        reason_codes = ["bounded_guidance_accepted"]
        raw_payloads: list[Mapping[str, Any] | str] = []
        try:
            payload = self.provider.infer(bev=bev, prompt=prompt)
            raw_payloads.append(payload)
            try:
                guidance = self._decode_validate(
                    payload, applicable_from_episode=current_episode + 1
                )
            except (TypeError, ValueError, json.JSONDecodeError) as initial_error:
                repair_prompt = dict(prompt)
                repair_prompt["schema_validation_error"] = {
                    "error": str(initial_error),
                    "instruction": (
                        "The previous output failed strict schema or numeric bounds. "
                        "Return a corrected complete object using only required fields "
                        "and values inside numeric_bounds."
                    ),
                }
                payload = self.provider.infer(bev=bev, prompt=repair_prompt)
                raw_payloads.append(payload)
                guidance = self._decode_validate(
                    payload, applicable_from_episode=current_episode + 1
                )
                reason_codes.insert(0, "schema_validation_retry")
            grounding = _observable_hazard_grounding(
                structured_scene, self.hazard_code_vocabulary
            )
            if grounding is not None and set(guidance.hazard_codes) != set(grounding):
                correction_prompt = dict(prompt)
                correction_prompt["semantic_grounding_verdict"] = {
                    "supported_hazard_codes": list(grounding),
                    "unsupported_hazard_codes": sorted(
                        set(self.hazard_code_vocabulary) - set(grounding)
                    ),
                    "instruction": (
                        "The previous hazard classification contradicted the structured "
                        "sensor evidence. hazard_codes MUST exactly equal "
                        "supported_hazard_codes; reassess numeric safety guidance for that "
                        "grounded hazard and return the complete output object."
                    ),
                }
                corrected = self.provider.infer(bev=bev, prompt=correction_prompt)
                raw_payloads.append(corrected)
                guidance = self._decode_validate(
                    corrected, applicable_from_episode=current_episode + 1
                )
                if set(guidance.hazard_codes) != set(grounding):
                    raise ValueError(
                        "VLM hazard codes contradict structured sensor evidence after retry."
                    )
                guidance = VLMGuidance(
                    minimum_ttc_delta=guidance.minimum_ttc_delta,
                    minimum_pet_delta=guidance.minimum_pet_delta,
                    collision_threshold_multiplier=guidance.collision_threshold_multiplier,
                    reward_multipliers=guidance.reward_multipliers,
                    hazard_codes=guidance.hazard_codes,
                    confidence=guidance.confidence,
                    source="vlm_structured_output_grounding_retry",
                    applicable_from_episode=guidance.applicable_from_episode,
                )
                reason_codes.insert(0, "semantic_grounding_retry")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            decision = VLMDecision(
                VLMGuidance(applicable_from_episode=current_episode + 1),
                True,
                False,
                ("invalid_structured_guidance", type(exc).__name__),
                simulation_time,
                {
                    "error": str(exc),
                    "provider_payloads": raw_payloads,
                },
            )
            self.last_decision = decision
            return decision
        decision = VLMDecision(
            guidance,
            True,
            True,
            tuple(reason_codes),
            simulation_time,
            {"provider_payloads": raw_payloads},
        )
        self.last_decision = decision
        return decision

    def _decode_validate(
        self, payload: Mapping[str, Any] | str, *, applicable_from_episode: int
    ) -> VLMGuidance:
        if isinstance(payload, str):
            payload = json.loads(payload)
        return self._validate(payload, applicable_from_episode=applicable_from_episode)

    def _validate(
        self, payload: Mapping[str, Any], *, applicable_from_episode: int
    ) -> VLMGuidance:
        if not isinstance(payload, Mapping):
            raise TypeError("VLM output must be a mapping.")
        unknown = set(payload) - self._ALLOWED_KEYS
        if unknown:
            raise ValueError(f"Unexpected VLM output fields: {sorted(unknown)}")
        reward_multipliers = payload.get("reward_multipliers", {})
        if not isinstance(reward_multipliers, Mapping):
            raise TypeError("reward_multipliers must be a mapping.")
        if set(reward_multipliers) - self.reward_keys:
            raise ValueError(
                "VLM attempted to adjust a non-registered reward component."
            )
        bounded_rewards = {
            str(key): _bounded(
                float(value), self.bounds.reward_multiplier, f"reward_multipliers.{key}"
            )
            for key, value in reward_multipliers.items()
        }
        hazards = payload.get("hazard_codes", ())
        if not isinstance(hazards, (list, tuple)) or any(
            not isinstance(item, str) for item in hazards
        ):
            raise TypeError("hazard_codes must be a sequence of strings.")
        if self.hazard_code_vocabulary and set(hazards) - set(
            self.hazard_code_vocabulary
        ):
            raise ValueError(
                "VLM emitted a hazard code outside the registered vocabulary."
            )
        confidence = float(payload.get("confidence", 0.0))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1].")
        return VLMGuidance(
            minimum_ttc_delta=_bounded(
                float(payload.get("minimum_ttc_delta", 0.0)),
                self.bounds.minimum_ttc_delta,
                "minimum_ttc_delta",
            ),
            minimum_pet_delta=_bounded(
                float(payload.get("minimum_pet_delta", 0.0)),
                self.bounds.minimum_pet_delta,
                "minimum_pet_delta",
            ),
            collision_threshold_multiplier=_bounded(
                float(payload.get("collision_threshold_multiplier", 1.0)),
                self.bounds.collision_threshold_multiplier,
                "collision_threshold_multiplier",
            ),
            reward_multipliers=bounded_rewards,
            hazard_codes=tuple(sorted(set(hazards))),
            confidence=confidence,
            source="vlm_structured_output",
            applicable_from_episode=applicable_from_episode,
        )


class BaselineVLMProvider:
    """Deterministic provider used when no reviewed VLM endpoint is configured."""

    def infer(self, *, bev: Any, prompt: Mapping[str, Any]) -> Mapping[str, Any]:
        del bev, prompt
        return {
            "minimum_ttc_delta": 0.0,
            "minimum_pet_delta": 0.0,
            "collision_threshold_multiplier": 1.0,
            "reward_multipliers": {},
            "hazard_codes": [],
            "confidence": 1.0,
        }


class StructuredObservationVLMProvider:
    """Offline bounded System-2 provider driven by explicit observations.

    It has no vehicle-control authority and does not infer from hidden labels.
    This provider exists to validate the VLM contract and long-tail plumbing
    when an external multimodal endpoint is unavailable; replacing it with the
    OpenAI-compatible provider leaves the planner, bounds, and audit schema
    unchanged.
    """

    def infer(self, *, bev: Any, prompt: Mapping[str, Any]) -> Mapping[str, Any]:
        del bev
        scene = prompt.get("scene", {})
        if not isinstance(scene, Mapping):
            raise ValueError("Structured VLM scene must be a mapping.")
        hazards: list[str] = []
        minimum_ttc_delta = 0.0
        minimum_pet_delta = 0.0
        threshold_multiplier = 1.0
        reward_multipliers: dict[str, float] = {}

        road = scene.get("road_surface")
        if isinstance(road, Mapping):
            acceleration = float(road.get("vehicle_acceleration_limit_mps2", 2.6))
            deceleration = float(road.get("vehicle_deceleration_limit_mps2", 4.5))
            if acceleration < 2.6 or deceleration < 4.5:
                hazards.append("LOW_FRICTION_WEATHER")
                minimum_ttc_delta = 0.5
                minimum_pet_delta = 0.3
                threshold_multiplier = 0.8
                reward_multipliers = {"safety": 1.2, "throughput": 0.9}

        obstacle = scene.get("stationary_conflict_zone_vehicle")
        if isinstance(obstacle, Mapping) and bool(obstacle.get("present", False)):
            hazards.append("CONFLICT_ZONE_OBSTACLE")
            minimum_ttc_delta = max(minimum_ttc_delta, 0.8)
            minimum_pet_delta = max(minimum_pet_delta, 0.5)
            threshold_multiplier = min(threshold_multiplier, 0.7)
            reward_multipliers = {"safety": 1.2, "throughput": 0.9}

        priority = scene.get("priority_vehicle")
        if (
            isinstance(priority, Mapping)
            and bool(priority.get("present", False))
            and bool(priority.get("statutory_priority_required", False))
        ):
            hazards.append("EMERGENCY_VEHICLE_PRIORITY")
            reward_multipliers = {
                **reward_multipliers,
                "throughput": 1.2,
                "coordination_stability": 1.1,
            }
        return {
            "minimum_ttc_delta": minimum_ttc_delta,
            "minimum_pet_delta": minimum_pet_delta,
            "collision_threshold_multiplier": threshold_multiplier,
            "reward_multipliers": reward_multipliers,
            "hazard_codes": sorted(set(hazards)),
            "confidence": 1.0,
        }


class EpisodeVLMGuidanceCoordinator:
    """Render current BEV, query at low frequency, and activate guidance next episode."""

    def __init__(
        self,
        planner: StructuredVLMPlanner,
        renderer: Any,
        *,
        output_dir: Path,
        event_codes: Sequence[str] = (),
        expected_hazard_codes: Sequence[str] = (),
        structured_scene_provider: Any | None = None,
    ) -> None:
        self.planner = planner
        self.renderer = renderer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.output_dir / "vlm_decisions.jsonl"
        self.event_codes = tuple(sorted(set(str(code) for code in event_codes)))
        self.expected_hazard_codes = frozenset(
            str(code) for code in expected_hazard_codes
        )
        self.structured_scene_provider = structured_scene_provider
        self.current_episode = 0
        self.active_guidance = VLMGuidance()
        self.pending_guidance: VLMGuidance | None = None
        self.query_count = 0
        self.accepted_count = 0
        self.expected_hazard_hit_count = 0
        self.active_hazard_query_count = 0
        self.hazard_false_positive_count = 0
        self.hazard_wrong_class_count = 0

    def begin_episode(
        self, episode: int, *, event_codes: Sequence[str] | None = None
    ) -> VLMGuidance:
        if episode < self.current_episode:
            raise ValueError("VLM episode index cannot move backwards.")
        self.current_episode = int(episode)
        if event_codes is not None:
            self.event_codes = tuple(sorted(set(str(code) for code in event_codes)))
        if (
            self.pending_guidance is not None
            and self.pending_guidance.applicable_from_episode <= self.current_episode
        ):
            self.active_guidance = self.pending_guidance
            self.pending_guidance = None
        self.planner.reset_episode_clock()
        return self.active_guidance

    def set_structured_scene_provider(self, provider: Any | None) -> None:
        self.structured_scene_provider = provider

    def __call__(self, context: Any) -> VLMGuidance:
        states = tuple(getattr(context, "vehicle_states", ()))
        bev = self.renderer.render(states)
        candidates = tuple(getattr(context, "candidates", ()))
        dynamic_scene: dict[str, Any] = {}
        if self.structured_scene_provider is not None:
            value = self.structured_scene_provider()
            if not isinstance(value, Mapping):
                raise TypeError("structured_scene_provider must return a mapping.")
            dynamic_scene = dict(value)
        dynamic_events = dynamic_scene.pop("event_trigger_codes", ())
        decision = self.planner.evaluate(
            simulation_time=float(context.simulation_time),
            current_episode=self.current_episode,
            bev=bev,
            structured_scene={
                "vehicle_count": len(states),
                "icv_count": sum(
                    str(getattr(state, "vehicle_type", "")).upper() == "ICV"
                    for state in states
                ),
                "hdv_count": sum(
                    str(getattr(state, "vehicle_type", "")).upper() == "HDV"
                    for state in states
                ),
                "inside_conflict_zone_count": sum(
                    bool(getattr(state, "inside_target_junction", False))
                    for state in states
                ),
                "current_phase_id": getattr(context, "current_phase_id", None),
                "candidate_phase_ids": [
                    candidate.phase_id for candidate in candidates if candidate.feasible
                ],
                "clearance_required": bool(
                    getattr(context, "clearance_required", False)
                ),
                **dynamic_scene,
            },
            event_codes=tuple(self.event_codes) + tuple(dynamic_events),
        )
        if decision.queried:
            self.query_count += 1
            self.accepted_count += int(decision.accepted)
            if decision.accepted:
                if (
                    self.pending_guidance is None
                    or decision.guidance.hazard_codes
                    or not self.pending_guidance.hazard_codes
                ):
                    self.pending_guidance = decision.guidance
                predicted = set(decision.guidance.hazard_codes)
                scene_active = bool(dynamic_scene.get("scene_change_active", False))
                if scene_active:
                    self.active_hazard_query_count += 1
                    if predicted == self.expected_hazard_codes:
                        self.expected_hazard_hit_count += 1
                    else:
                        self.hazard_wrong_class_count += 1
                elif predicted:
                    self.hazard_false_positive_count += 1
            self._append(decision)
        return self.active_guidance

    def audit(self) -> dict[str, Any]:
        return {
            "schema_version": "episode_vlm_guidance_audit_v1",
            "current_episode": self.current_episode,
            "query_count": self.query_count,
            "accepted_count": self.accepted_count,
            "acceptance_rate": self.accepted_count / max(self.query_count, 1),
            "expected_hazard_codes": sorted(self.expected_hazard_codes),
            "expected_hazard_hit_count": self.expected_hazard_hit_count,
            "active_hazard_query_count": self.active_hazard_query_count,
            "hazard_false_positive_count": self.hazard_false_positive_count,
            "hazard_wrong_class_count": self.hazard_wrong_class_count,
            "expected_hazard_hit_rate": self.expected_hazard_hit_count
            / max(self.active_hazard_query_count, 1),
            "guidance_applies_at_episode_boundary_only": True,
            "active_guidance": _guidance_dict(self.active_guidance),
            "pending_guidance": (
                _guidance_dict(self.pending_guidance)
                if self.pending_guidance is not None
                else None
            ),
        }

    def _append(self, decision: VLMDecision) -> None:
        payload = {
            "simulation_time": decision.simulation_time,
            "episode": self.current_episode,
            "queried": decision.queried,
            "accepted": decision.accepted,
            "reason_codes": list(decision.reason_codes),
            "guidance": _guidance_dict(decision.guidance),
            "diagnostic": dict(decision.diagnostic),
        }
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


class OpenAICompatibleVLMProvider:
    """Vision provider using an OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 30.0,
        maximum_tokens: int = 512,
    ) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("VLM endpoint must use http or https.")
        if not model or timeout_seconds <= 0.0 or maximum_tokens <= 0:
            raise ValueError("VLM provider configuration is invalid.")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_seconds = float(timeout_seconds)
        self.maximum_tokens = int(maximum_tokens)

    def infer(self, *, bev: Any, prompt: Mapping[str, Any]) -> Mapping[str, Any] | str:
        image_url = _bev_data_url(bev)
        grounding = prompt.get("semantic_grounding_verdict")
        grounding_instruction = ""
        if isinstance(grounding, Mapping):
            supported = grounding.get("supported_hazard_codes", [])
            grounding_instruction = (
                "MANDATORY SENSOR-GROUNDING CORRECTION: Independent structured "
                "perception supports exactly these hazard_codes: "
                f"{json.dumps(supported)}. The hazard_codes output MUST equal that "
                "list exactly. Do not repeat an unsupported previous class. "
            )
        schema_error = prompt.get("schema_validation_error")
        schema_instruction = ""
        if isinstance(schema_error, Mapping):
            schema_instruction = (
                "MANDATORY OUTPUT REPAIR: The previous response violated the strict "
                "output schema or numeric bounds. Return all and only the required "
                "fields, use valid JSON types, and keep every number within "
                "numeric_bounds. "
            )
        priority_instruction = grounding_instruction + schema_instruction
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are the slow safety planner for an unsignalized intersection. "
                        "Analyze the current BEV and structured sensor observations. Return exactly "
                        "one JSON object with only the required output fields. Do not copy the input, "
                        "do not explain reasoning, and do not issue vehicle commands. Select zero or "
                        "more hazard codes only from the allowed vocabulary. All numeric guidance must "
                        "stay inside the supplied bounds. event_codes are scheduler metadata and must "
                        "never be copied into hazard_codes. reward_multipliers may use only the allowed "
                        "reward multiplier keys."
                        + (" " + priority_instruction if priority_instruction else "")
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                priority_instruction
                                + "Assess this scene now. Output the guidance result object, not the "
                                "request object. The output must contain minimum_ttc_delta, "
                                "minimum_pet_delta, collision_threshold_multiplier, reward_multipliers, "
                                "hazard_codes, and confidence.\nINPUT:\n"
                                + json.dumps(prompt, sort_keys=True)
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
            "max_tokens": self.maximum_tokens,
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"VLM endpoint request failed: {type(exc).__name__}"
            ) from exc
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                "VLM endpoint response does not contain message content."
            ) from exc
        if isinstance(content, Mapping):
            return content
        if not isinstance(content, str):
            raise ValueError("VLM message content must be JSON text or a mapping.")
        return content


def build_vlm_provider(config: Mapping[str, Any]) -> VLMProvider:
    provider = str(config.get("provider", "baseline"))
    if provider == "baseline":
        return BaselineVLMProvider()
    if provider in {"structured_local", "local_structured"}:
        return StructuredObservationVLMProvider()
    if provider != "openai_compatible":
        raise ValueError(f"Unsupported VLM provider: {provider}")
    endpoint = str(
        config.get("endpoint")
        or os.environ.get(str(config.get("endpoint_env", "VLM_ENDPOINT")), "")
    )
    return OpenAICompatibleVLMProvider(
        endpoint=endpoint,
        model=str(
            config.get("model")
            or os.environ.get(str(config.get("model_env", "VLM_MODEL")), "")
        ),
        api_key_env=str(config.get("api_key_env", "OPENAI_API_KEY")),
        timeout_seconds=float(config.get("timeout_seconds", 30.0)),
        maximum_tokens=int(config.get("maximum_tokens", 512)),
    )


def _bev_data_url(bev: Any) -> str:
    if isinstance(bev, str) and bev.startswith("data:image/"):
        return bev
    if isinstance(bev, (str, Path)):
        data = Path(bev).read_bytes()
    elif isinstance(bev, bytes):
        data = bev
    else:
        array = np.asarray(bev)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("BEV image must be RGB [height, width, 3].")
        data = encode_png_rgb(array)
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _bounded(value: float, bounds: tuple[float, float], field_name: str) -> float:
    if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"{field_name} must be in {bounds}.")
    return value


def _observable_hazard_grounding(
    scene: Mapping[str, Any], vocabulary: Sequence[str]
) -> tuple[str, ...] | None:
    """Map explicit perception fields to the registered Stage-4 hazard vocabulary."""

    known_codes = {
        "LOW_FRICTION_WEATHER",
        "CONFLICT_ZONE_OBSTACLE",
        "EMERGENCY_VEHICLE_PRIORITY",
    }
    registered = set(vocabulary)
    if not registered or not registered.issubset(known_codes):
        return None
    if not bool(scene.get("scene_change_active", False)):
        return ()

    supported: set[str] = set()
    road_surface = scene.get("road_surface", {})
    if isinstance(road_surface, Mapping):
        reduced_dynamics = road_surface.get("reduced_dynamics_present")
        has_measured_limits = any(
            key in road_surface
            for key in (
                "vehicle_acceleration_limit_mps2",
                "vehicle_deceleration_limit_mps2",
                "vehicle_emergency_deceleration_limit_mps2",
            )
        )
        if reduced_dynamics is True or (
            reduced_dynamics is None and has_measured_limits
        ):
            supported.add("LOW_FRICTION_WEATHER")

    obstacle = scene.get("stationary_conflict_zone_vehicle", {})
    if isinstance(obstacle, Mapping) and bool(obstacle.get("present", False)):
        supported.add("CONFLICT_ZONE_OBSTACLE")

    priority = scene.get("priority_vehicle", {})
    if (
        isinstance(priority, Mapping)
        and bool(priority.get("present", False))
        and bool(priority.get("statutory_priority_required", False))
    ):
        supported.add("EMERGENCY_VEHICLE_PRIORITY")
    return tuple(sorted(supported & registered))


def _guidance_dict(guidance: VLMGuidance) -> dict[str, Any]:
    return {
        "minimum_ttc_delta": guidance.minimum_ttc_delta,
        "minimum_pet_delta": guidance.minimum_pet_delta,
        "collision_threshold_multiplier": guidance.collision_threshold_multiplier,
        "reward_multipliers": dict(guidance.reward_multipliers),
        "hazard_codes": list(guidance.hazard_codes),
        "confidence": guidance.confidence,
        "source": guidance.source,
        "applicable_from_episode": guidance.applicable_from_episode,
    }
