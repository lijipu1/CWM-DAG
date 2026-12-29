"""Diagnostic ablation of one Actor output; keep the reservation/safety stack.

Example: python scripts/run_action_channel_ablation.py --channel delay
  --output outputs/new --penetrations 0.6 --seeds 73
All ordinary evaluator arguments are forwarded. This is not a trained policy.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402


def ablate(action, active_slot_mask, channel):
    values = np.asarray(action, np.float32).reshape(-1, 4).copy()
    active = np.asarray(active_slot_mask).reshape(-1) > 0.5
    if values.shape[0] != active.size or not np.isfinite(values).all():
        raise ValueError("Invalid action/mask")
    if channel != "none":
        column, value = {"priority": (1, 0.5), "delay": (2, 0.0),
                         "speed": (3, 0.0)}[channel]
        values[active, column] = value
    return values.reshape(-1)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--channel", choices=("none", "priority", "delay", "speed"), required=True)
    args, forwarded = p.parse_known_args()
    if "--resume" in forwarded or "--efss-baseline" in forwarded:
        p.error("Use a fresh learned-policy episode for this diagnostic")
    for flag, value in (("--curriculum-config", "configs/historical_v348.yaml"),
                        ("--world-model", "weights/world_model"),
                        ("--actor", "weights/actor")):
        if not any(item == flag or item.startswith(flag + "=") for item in forwarded):
            forwarded.extend((flag, value))
    from run_parallel_historical_matrix import fingerprint, FINGERPRINT_SCHEMA
    from src.control.v39_dreamer_runtime import V39DreamerPolicyBackend

    class DiagnosticPolicy(V39DreamerPolicyBackend):
        def reset(self):
            super().reset()
            self.diagnostic_modified_value_count = 0
            self.diagnostic_active_count = 0
            self.diagnostic_sum = np.zeros(4, np.float64)
            self.diagnostic_max = np.zeros(4, np.float64)

        def select(self, encoding, *, active_slot_mask, simulation_time):
            original = super().select(encoding, active_slot_mask=active_slot_mask,
                                      simulation_time=simulation_time)
            altered = ablate(original, active_slot_mask, args.channel)
            self.diagnostic_modified_value_count += int(np.count_nonzero(original != altered))
            active_rows = original.reshape(-1, 4)[np.asarray(active_slot_mask) > .5]
            self.diagnostic_active_count += len(active_rows)
            self.diagnostic_sum += active_rows.sum(axis=0, dtype=np.float64)
            if len(active_rows):
                self.diagnostic_max = np.maximum(self.diagnostic_max, active_rows.max(axis=0))
            # The next RSSM posterior must receive the action actually proposed
            # to the decoder, including the diagnostic intervention.
            self.previous_action = altered.copy()
            self.last_action = altered.copy()
            return altered

        def audit(self):
            return {**super().audit(), "diagnostic_action_channel": args.channel,
                    "trained_policy_improvement": False,
                    "diagnostic_modified_value_count": self.diagnostic_modified_value_count,
                    "diagnostic_active_count": self.diagnostic_active_count,
                    "original_active_action_mean": (self.diagnostic_sum / max(1, self.diagnostic_active_count)).tolist(),
                    "original_active_action_max": self.diagnostic_max.tolist(),
                    "posterior_action_semantics": "intervened_actor_proposal_t_minus_1"}

    spec = importlib.util.spec_from_file_location("action_ablation_evaluator",
        ROOT / "scripts/163_run_v39_fixed_penetration_paired_matrix.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator.V39DreamerPolicyBackend = DiagnosticPolicy
    original_write_report = evaluator._write_report

    def report(*a, **kw):
        kw["policy_condition"] = "diagnostic_actor_" + args.channel + "_ablation"
        return original_write_report(*a, **kw)

    evaluator._write_report = report
    sys.argv = [sys.argv[0], *forwarded]
    parsed = evaluator.parse_args()
    output = (ROOT / parsed.output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        p.error("Output must be a new directory inside the project")
    output.mkdir(parents=True)
    before = fingerprint(ROOT)
    manifest = {"channel": args.channel, "arguments": forwarded, "files": before,
                "fingerprint_schema": FINGERPRINT_SCHEMA,
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "diagnostic_inputs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    completed = False
    try:
        result = evaluator.main()
        completed = result == 0
        return result
    finally:
        after = fingerprint(ROOT)
        (output / "diagnostic_input_check.json").write_text(json.dumps({
            "completed": completed, "runtime_inputs_unchanged": before == after,
            "changed": sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k)),
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
