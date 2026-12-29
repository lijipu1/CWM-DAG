"""Offline causal branch by deterministic replay from episode start.

Keep SSM and all original simulation settings. Save SUMO RNG and precise state
at the first feasible multi-vehicle repair after warmup, together with complete
serializable controller state and RSSM/Actor carries. The repair branch changes
only that one event. A second baseline run is required as the no-op control.
This avoids assuming that SUMO save/load restores every car-following or SSM
device state. Branch results are not a complete-matrix acceptance result.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import xml.etree.ElementTree as ET


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--branch", choices=("baseline", "repair"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--penetration", type=float, default=.6)
    p.add_argument("--seed", type=int, default=73)
    args = p.parse_args()
    root = args.project_root.resolve(strict=True)
    output = args.output.resolve()
    if not output.is_relative_to(root):
        p.error("Output must remain inside the selected project root")
    if output.exists():
        p.error("Use a new output directory")
    output.mkdir(parents=True)
    sys.path.insert(0, str(root))
    os.chdir(root)
    for name, value in {"JAX_PLATFORMS": "cpu", "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ.setdefault(name, value)
    import numpy as np
    from src.baselines import rule_episode_runner as runner
    from src.control.v39_model_driven_controller import V39ModelDrivenController
    from src.control.atomic_cohort_repair import prepare_cohort_repair
    from src.control.v39_model_driven_controller import _approach_is_physically_irreversible

    def normalize(text):
        text = text.replace("\\", "/")
        return text.replace(output.as_posix(), "<RUN_OUTPUT>")

    def canonical(value):
        if value is None or isinstance(value, (bool, int, str)):
            return normalize(value) if isinstance(value, str) else value
        if isinstance(value, float):
            return value if np.isfinite(value) else {"float": repr(value)}
        if isinstance(value, Path):
            return normalize(str(value))
        if isinstance(value, np.random.Generator):
            return canonical(value.bit_generator.state)
        if isinstance(value, Mapping):
            return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
        if isinstance(value, (set, frozenset)):
            return sorted((canonical(v) for v in value), key=lambda x: json.dumps(x, sort_keys=True))
        if isinstance(value, (list, tuple)):
            return [canonical(v) for v in value]
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            array = np.asarray(value)
            return {"shape": list(array.shape), "dtype": str(array.dtype),
                    "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
        if is_dataclass(value):
            return {f.name: canonical(getattr(value, f.name)) for f in fields(value)}
        if isinstance(value, types.ModuleType):
            return {"module": value.__name__}
        if isinstance(value, (types.FunctionType, types.MethodType, types.BuiltinFunctionType)):
            return {"callable": f"{value.__module__}.{value.__qualname__}"}
        if hasattr(value, "__dict__"):
            return {"type": f"{type(value).__module__}.{type(value).__qualname__}",
                    "state": canonical(vars(value))}
        raise TypeError(f"Cannot fingerprint runtime state: {type(value)}")

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False).encode("utf-8")).hexdigest()

    original_command = runner._libsumo_command
    def command_with_rng(config, directory):
        return original_command(config, directory) + ["--save-state.rng", "true", "--save-state.precision", "17"]
    runner._libsumo_command = command_with_rng

    class BranchController(V39ModelDrivenController):
        def decide_roadside(self, simulation_time, *, libsumo=None):
            self._branch_libsumo = libsumo
            return super().decide_roadside(simulation_time, libsumo=libsumo)

        def _try_atomic_cohort_repair(self, vehicle_id, *, simulation_time, fixed_windows):
            if getattr(self, "_branch_selected", False) or simulation_time < 60:
                return False
            immutable = frozenset(v for v, s in self.state_by_vehicle.items()
                if s.inside_target_junction or _approach_is_physically_irreversible(s,
                    braking_deceleration_mps2=self.joint_config.comfortable_deceleration_mps2)) | frozenset(self._committed_passages)
            proposal = prepare_cohort_repair(root_id=vehicle_id, simulation_time=simulation_time,
                passages=self._accepted_passages,
                requests={r.vehicle_id: r for r in self.request_manager.active_requests()},
                immutable_ids=immutable, fixed_windows=fixed_windows, manager=self.reservation_manager,
                anchor_entry_times=self._provisional_anchor_entry_times,
                control_interval_seconds=self.timing.vehicle_decision_interval,
                maximum_delay_seconds=self.efss_projector.efss_config.maximum_slot_delay_seconds,
                planning_horizon_seconds=self.joint_config.planning_horizon_seconds,
                maximum_acceleration_mps2=self.joint_config.maximum_acceleration_mps2,
                comfortable_deceleration_mps2=self.joint_config.comfortable_deceleration_mps2,
                maximum_initial_deceleration_mps2=self._maximum_recoverable_initial_deceleration_mps2,
                maximum_jerk_mps3=self.trajectory_planner.config.maximum_jerk_mps3)
            if not proposal.ready or len(proposal.affected_ids) < 2:
                return False
            policy = self.policy_backend
            dynamic_policy = {key: getattr(policy, key) for key in (
                "rng", "previous_action", "last_time", "last_action", "latest_latent",
                "posterior_step_count", "actor_call_count", "world_model_checkpoint_id", "actor_checkpoint_id")}
            dynamic_policy.update(enc_carry=policy.updater.enc_carry, dyn_carry=policy.updater.dyn_carry)
            state = {key: canonical(value) for key, value in vars(self).items()
                     if not key.startswith("_branch_") and key != "policy_backend"}
            state["policy_backend"] = canonical(dynamic_policy)
            sumo_path = output / "branch_sumo_state.xml"
            self._branch_libsumo.simulation.saveState(str(sumo_path))
            xml = ET.parse(sumo_path).getroot()
            def xml_state(node):
                return [node.tag, canonical(node.attrib), (node.text or "").strip(),
                        [xml_state(child) for child in node]]
            sumo_state = xml_state(xml)
            snapshot = {"simulation_time": simulation_time, "root_id": vehicle_id,
                "affected_ids": sorted(proposal.affected_ids), "controller_state": state,
                "controller_sha256": digest(state), "component_sha256": {k: digest(v) for k, v in state.items()},
                "sumo_state_sha256": digest(sumo_state),
                "sumo_rng_tags": sorted({node.tag for node in xml.iter() if "rng" in node.tag.lower()}),
                "proposal": canonical(proposal), "branch": args.branch}
            (output / "branch_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
            self._branch_selected = True
            if args.branch == "repair":
                result = super()._try_atomic_cohort_repair(vehicle_id,
                    simulation_time=simulation_time, fixed_windows=fixed_windows)
                if not result:
                    raise RuntimeError("Repeated preparation disagreed before branch commit")
                return result
            return False

    spec = importlib.util.spec_from_file_location("same_state_evaluator", root / "scripts/163_run_v39_fixed_penetration_paired_matrix.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator.V39ModelDrivenController = BranchController
    sys.argv = [str(root / "run_evaluation.py"), "--output", str(output),
        "--curriculum-config", str(root / "configs/historical_v348.yaml"),
        "--world-model", str(root / "weights/world_model"), "--actor", str(root / "weights/actor"),
        "--penetrations", str(args.penetration), "--seeds", str(args.seed)]
    result = evaluator.main()
    if not (output / "branch_snapshot.json").exists():
        raise RuntimeError("No eligible multi-vehicle branch; no causal comparison available")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
