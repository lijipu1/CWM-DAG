#!/usr/bin/env python3
"""One-line summaries of paired runs: name=glob ... (wraps compare_paired_runs)."""
import importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("c", Path(__file__).with_name("compare_paired_runs.py"))
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
fn = next(getattr(c, n) for n in dir(c) if n in ("summarize", "summarise", "summary", "score_run", "score"))
for arg in sys.argv[1:]:
    name, pat = arg.split("=", 1)
    d = fn(pat)
    print(f"{name:22s} n{d['pairs']:4d} ICV dW {d['icv_wait_delta']:+.3f} dTL {d['icv_time_loss_delta']:+.3f} tails {d['icv_tails_original_2s_6.5s']:4d} >2s {d['icv_regressed_over_2s_time_loss']:4d} max {d['icv_max_time_loss_regression']:5.1f} | HDV dTL {d['hdv_time_loss_delta']:+.3f} | safety {d['pairs_with_safety_or_completion_failure']} crit {d['control_relevant_critical_delta_total']}")
