"""Run the historical paired evaluator with read-only ownership diagnostics.

All evaluator arguments are forwarded. Each controlled scene gets a JSONL
trace. This captures decision evidence, not a resumable SUMO/RSSM snapshot.
Verify probe results with compare_reproduction.py before interpreting them.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, is_dataclass
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from src.control.v39_model_driven_controller import (  # noqa: E402
    V39ModelDrivenController, _passage_has_hard_window_conflict,
)


def serializable(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Unsupported trace type: {type(value)}")


class ProbedController(V39ModelDrivenController):
    def _emit_probe(self, record):
        stream = getattr(self, "_probe_stream", None)
        if stream is not None:
            stream.write(json.dumps(record, default=serializable, allow_nan=False) + "\n")

    def _revalidate_transaction_locks(self, simulation_time, *, fixed_windows):
        self._probe_context = ("transaction_lock_revalidation", simulation_time, fixed_windows)
        try:
            return super()._revalidate_transaction_locks(simulation_time, fixed_windows=fixed_windows)
        finally:
            self._probe_context = None

    def _revalidate_provisional_passages(self, simulation_time, *, fixed_windows):
        self._probe_context = ("provisional_revalidation", simulation_time, fixed_windows)
        try:
            return super()._revalidate_provisional_passages(simulation_time, fixed_windows=fixed_windows)
        finally:
            self._probe_context = None

    def _drop_passage(self, vehicle_id, *, preserve_anchor=False):
        if getattr(self, "_probe_stream", None) is None:
            return super()._drop_passage(vehicle_id, preserve_anchor=preserve_anchor)
        before = dict(self._accepted_passages)
        context = getattr(self, "_probe_context", None)
        phase, time, windows = context or (
            "other_drop", self._last_observation_time,
            getattr(self, "_latest_fixed_windows", ()),
        )
        passage = before.get(vehicle_id)
        conflicts = [w for w in windows if passage is not None and
                     _passage_has_hard_window_conflict(passage, (w,),
                         reservation_manager=self.reservation_manager)]
        request = self.request_manager.get(vehicle_id)
        record = {
            "event": "drop_passage", "phase": phase, "simulation_time": time,
            "vehicle_id": vehicle_id, "preserve_anchor": preserve_anchor,
            "passage": passage, "state": self.state_by_vehicle.get(vehicle_id),
            "request": request, "conflicting_windows": conflicts,
            "window_snapshot_is_revalidation_input": context is not None,
            "missed": passage is not None and passage.entry_time < time - self.reservation_manager.config.missed_slot_tolerance_seconds,
            "downstream_blocked": request is not None and not request.downstream_available,
        }
        result = super()._drop_passage(vehicle_id, preserve_anchor=preserve_anchor)
        removed = set(before) - set(self._accepted_passages)
        record["removed_passages"] = [before[v] for v in sorted(removed)]
        self._emit_probe(record)
        return result

    def _append_control_row(self, simulation_time, command, passage):
        result = super()._append_control_row(simulation_time, command, passage)
        state = command.state
        profile = self._trajectory_profiles.get(state.vehicle_id)
        if (profile is not None and not state.inside_target_junction
                and state.distance_to_stop_line is not None
                and state.vehicle_id in self._transaction_locked_passages):
            expected_remaining = profile.distance_m - profile.distance_at(simulation_time)
            error = float(state.distance_to_stop_line) - expected_remaining
            if abs(error) > 0.2 or state.speed < 3.0:
                self._emit_probe({
                    "event": "profile_execution_error", "simulation_time": simulation_time,
                    "vehicle_id": state.vehicle_id, "state": state, "passage": passage,
                    "profile": profile, "expected_remaining_m": expected_remaining,
                    "remaining_error_m": error, "planned_speed_mps": profile.speed_at(simulation_time),
                    "command": command,
                    "transaction_successor_ids": sorted(other_id for other_id, other in self._accepted_passages.items()
                        if other_id != state.vehicle_id and state.vehicle_id in other.transaction_predecessor_ids),
                    "previous_priority_override": state.vehicle_id in self.junction_priority_override_vehicle_ids,
                })
        # Generic physical predicates; no offline native answers or ID filters.
        if not state.inside_target_junction and (
            state.speed < 1.0 or (passage is None and
                                 state.distance_to_stop_line is not None and
                                 state.distance_to_stop_line <= 30.0)
        ):
            self._emit_probe({
                "event": "slow_or_unreserved_command", "simulation_time": simulation_time,
                "vehicle_id": state.vehicle_id, "command": command, "passage": passage,
                "owner": ("committed" if state.vehicle_id in self._committed_passages else
                          "locked" if state.vehicle_id in self._transaction_locked_passages else
                          "provisional" if state.vehicle_id in self._provisional_passages else
                          "native" if state.vehicle_id in self._native_no_regret_vehicle_ids else "none"),
                "trajectory_profile_present": state.vehicle_id in self._trajectory_profiles,
                "replan_safe_approach": state.vehicle_id in self._replan_safe_approach_vehicle_ids,
                "hold_until": self._replan_hold_until_by_vehicle.get(state.vehicle_id),
                "anchor_entry": self._provisional_anchor_entry_times.get(state.vehicle_id),
                "fixed_windows": self._latest_fixed_windows,
                "native_priority": self._latest_native_hdv_priority,
                "leader": self.leader_info_by_vehicle.get(state.vehicle_id),
                "live_conflicts": self._live_conflict_ids_by_vehicle.get(state.vehicle_id, ()),
                "hard_pair_conflicts": [{
                    "window": window,
                    "state": self.state_by_vehicle.get(window.vehicle_id),
                    "intervals": self.reservation_manager.pair_conflict_intervals(passage.as_window(), window),
                } for window in self._latest_fixed_windows if passage is not None and
                    _passage_has_hard_window_conflict(passage, (window,),
                        reservation_manager=self.reservation_manager)],
            })
        return result


def main():
    os.chdir(ROOT)
    spec = importlib.util.spec_from_file_location("historical_paired_evaluator",
        ROOT / "scripts/163_run_v39_fixed_penetration_paired_matrix.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    original_provider = evaluator._controller_provider
    evaluator.V39ModelDrivenController = ProbedController
    with ExitStack() as stack:
        def provider_wrapper(*args, **kwargs):
            provider = original_provider(*args, **kwargs)
            def provider_with_trace(runtime_dir, *provider_args, **provider_kwargs):
                factory = provider(runtime_dir, *provider_args, **provider_kwargs)
                def factory_with_trace(**factory_kwargs):
                    controller = factory(**factory_kwargs)
                    path = Path(runtime_dir) / "control_probe.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    controller._probe_stream = stack.enter_context(path.open("x", encoding="utf-8"))
                    controller._probe_context = None
                    return controller
                return factory_with_trace
            return provider_with_trace
        evaluator._controller_provider = provider_wrapper
        return evaluator.main()


if __name__ == "__main__":
    raise SystemExit(main())
