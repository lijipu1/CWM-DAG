from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ArtifactRecord:
    name: str
    path: Path | None
    manifest: Mapping[str, Any]
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path) if self.path else None,
            "status": self.status,
            "reason": self.reason,
            "manifest": dict(self.manifest),
        }


class ArtifactRegistry:
    """Resolve reviewed artifacts without silently accepting smoke checkpoints."""

    def __init__(self, project_root: Path, config: Mapping[str, Any]) -> None:
        self.project_root = Path(project_root).resolve()
        self.config = config
        self.explicit = dict(config.get("artifacts", {}))

    def resolve_all(self) -> dict[str, ArtifactRecord]:
        return {
            "vehicle_world_model": self._resolve(
                "vehicle_world_model",
                ("outputs/vehicle_dreamer/world_model_full_offline/best_checkpoint",),
                self._vehicle_world_model_gate,
            ),
            "vehicle_actor_critic": self._resolve(
                "vehicle_actor_critic",
                (
                    "outputs/vehicle_dreamer/m8c_d6_d7_*_gate_*/overall_gate.json",
                    "outputs/vehicle_dreamer/m8c_d6_d7_controlled_gate_*/overall_gate.json",
                    "outputs/vehicle_dreamer/m8c_d6_d7_controlled_gate/overall_gate.json",
                ),
                self._vehicle_actor_gate,
            ),
            "roadside_replay": self._resolve(
                "roadside_replay",
                ("outputs/hierarchical_dreamer/roadside_replay_v1/manifest.json",),
                self._roadside_replay_gate,
            ),
            "roadside_world_model": self._resolve(
                "roadside_world_model",
                (
                    "outputs/hierarchical_dreamer/roadside_world_model_approved_*/manifest.json",
                    "outputs/hierarchical_dreamer/roadside_world_model/best_checkpoint/manifest.json",
                ),
                self._roadside_world_model_gate,
            ),
            "roadside_posterior_latents": self._resolve(
                "roadside_posterior_latents",
                (
                    "outputs/hierarchical_dreamer/roadside_posterior_latents_*/manifest.json",
                    "outputs/hierarchical_dreamer/roadside_posterior_latents/manifest.json",
                ),
                self._latent_gate,
            ),
            "candidate_phase_counterfactual_data": self._resolve(
                "candidate_phase_counterfactual_data",
                ("outputs/hierarchical_dreamer/candidate_phase_counterfactual_*/manifest.json",),
                self._counterfactual_gate,
            ),
            "roadside_diffusion_dataset": self._resolve(
                "roadside_diffusion_dataset",
                (
                    "outputs/hierarchical_dreamer/roadside_diffusion_counterfactual_*/manifest.json",
                    "outputs/hierarchical_dreamer/roadside_diffusion_dataset_v1/manifest.json",
                ),
                self._diffusion_dataset_gate,
            ),
            "roadside_diffusion": self._resolve(
                "roadside_diffusion",
                (
                    "outputs/hierarchical_dreamer/roadside_diffusion_approved_*/manifest.json",
                    "outputs/hierarchical_dreamer/roadside_diffusion_full_offline_*/best_checkpoint/manifest.json",
                    "outputs/hierarchical_dreamer/roadside_diffusion/best_checkpoint/manifest.json",
                ),
                self._diffusion_checkpoint_gate,
            ),
            "roadside_actor_critic": self._resolve(
                "roadside_actor_critic",
                (
                    "outputs/hierarchical_dreamer/roadside_actor_critic_approved_*/manifest.json",
                    "outputs/hierarchical_dreamer/roadside_actor_full_offline_*/best_checkpoint/manifest.json",
                    "outputs/hierarchical_dreamer/roadside_actor_critic/best_safe_checkpoint/manifest.json",
                ),
                self._roadside_actor_gate,
            ),
        }

    def _resolve(self, name: str, patterns: Iterable[str], gate: Any) -> ArtifactRecord:
        explicit = self.explicit.get(name)
        candidates: list[Path] = []
        if explicit:
            candidates.append(self.project_root / str(explicit))
        for pattern in patterns:
            candidates.extend(self.project_root.glob(pattern))
        resolved: list[tuple[int, Path, Mapping[str, Any], str, str]] = []
        for candidate in candidates:
            manifest_path = candidate / "manifest.json" if candidate.is_dir() else candidate
            if not manifest_path.is_file():
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                accepted, status, reason = gate(manifest, manifest_path)
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                accepted, status, reason, manifest = False, "INVALID", f"{type(exc).__name__}: {exc}", {}
            priority = 2 if explicit and manifest_path == self._manifest_path(self.project_root / str(explicit)) else 1
            if accepted:
                priority += 10
            resolved.append((priority, manifest_path, manifest, status, reason))
        if not resolved:
            return ArtifactRecord(name, None, {}, "MISSING", "No matching artifact manifest exists.")
        _, path, manifest, status, reason = max(
            resolved, key=lambda item: (item[0], item[1].stat().st_mtime_ns)
        )
        return ArtifactRecord(name, path, manifest, status, reason)

    @staticmethod
    def _manifest_path(path: Path) -> Path:
        return path / "manifest.json" if path.is_dir() else path

    @staticmethod
    def _no_forbidden_seed(manifest: Mapping[str, Any]) -> bool:
        return int(manifest.get("seed100_access_count", 0)) == 0

    def _vehicle_world_model_gate(self, manifest: Mapping[str, Any], _path: Path):
        valid = bool(manifest.get("global_step", 0)) and bool(
            manifest.get("checkpoint_sha256") or manifest.get("sha256")
        )
        return valid, "READY" if valid else "INVALID", "trained checkpoint" if valid else "missing checkpoint metadata"

    def _vehicle_actor_gate(self, manifest: Mapping[str, Any], _path: Path):
        optimization_passed = bool(manifest.get("d6_pass")) and bool(manifest.get("d7_pass")) and bool(
            manifest.get("ready_for_M8_preflight")
        )
        conditioned = bool(manifest.get("roadside_latent_conditioned"))
        valid = optimization_passed and conditioned
        if valid:
            reason = "D6/D7 gate passed with trained Roadside latent conditioning"
        elif optimization_passed:
            reason = "D6/D7 passed, but the trained Actor does not consume Roadside latent context"
        else:
            reason = "D6/D7 gate has not passed"
        return valid, "READY" if valid else "BLOCKED", reason

    def _roadside_replay_gate(self, manifest: Mapping[str, Any], _path: Path):
        valid = self._no_forbidden_seed(manifest) and int(manifest.get("transition_count", 0)) > 0
        return valid, "READY" if valid else "INVALID", "reviewed offline replay" if valid else "invalid replay boundary"

    def _roadside_world_model_gate(self, manifest: Mapping[str, Any], _path: Path):
        valid = bool(manifest.get("approved_for_downstream")) and self._no_forbidden_seed(manifest)
        return valid, "TRAINED_READY" if valid else "BLOCKED", "approved full-offline checkpoint" if valid else "downstream approval absent"

    def _latent_gate(self, manifest: Mapping[str, Any], path: Path):
        latent_path = self.project_root / str(manifest.get("latent_path", ""))
        valid = self._no_forbidden_seed(manifest) and int(manifest.get("sample_count", 0)) > 0 and latent_path.is_file()
        return valid, "READY" if valid else "INVALID", "reviewed posterior latent export" if valid else f"latent payload missing for {path}"

    def _counterfactual_gate(self, manifest: Mapping[str, Any], _path: Path):
        valid = bool(manifest.get("approved_for_candidate_phase_risk_training")) and self._no_forbidden_seed(manifest)
        return valid, "READY" if valid else "BLOCKED", "approved SUMO counterfactual branches" if valid else "counterfactual approval absent"

    def _diffusion_dataset_gate(self, manifest: Mapping[str, Any], _path: Path):
        valid = bool(manifest.get("approved_for_candidate_phase_risk_training")) and self._no_forbidden_seed(manifest)
        return valid, "READY" if valid else "BLOCKED", "approved candidate-conditioned dataset" if valid else "risk-training approval absent"

    def _diffusion_checkpoint_gate(self, manifest: Mapping[str, Any], _path: Path):
        valid = bool(manifest.get("approved_for_control")) and self._no_forbidden_seed(manifest)
        return valid, "TRAINED_READY" if valid else "BLOCKED", "control-approved diffusion" if valid else "control approval absent"

    def _roadside_actor_gate(self, manifest: Mapping[str, Any], _path: Path):
        valid = bool(manifest.get("approved_for_control")) and self._no_forbidden_seed(manifest)
        return valid, "TRAINED_READY" if valid else "BLOCKED", "control-approved roadside actor" if valid else "control approval absent"
