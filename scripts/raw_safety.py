#!/usr/bin/env python3
"""Symmetric safety counts of paired runs: name=glob ...

``control_relevant_critical_encounter_count`` in the paired report compares all
ICV-involved native events with control-attributable controlled events, so a
controller that does nothing scores below zero.  This table reports counts
defined identically on both sides of the pair.
"""
import glob
import json
from pathlib import Path
import sys

KEYS = ("critical_encounter_count", "icv_involved_critical_encounter_count", "geometry_validated_encounter_count",
        "critical_ttc_conflict_count", "critical_drac_conflict_count", "critical_pet_conflict_count")


def table(pattern):
    n = 0
    native = dict.fromkeys(KEYS, 0)
    controlled = dict.fromkeys(KEYS, 0)
    worst = {"ttc": [1e9, 1e9], "drac": [0.0, 0.0], "pet": [1e9, 1e9]}
    for path in glob.glob(pattern + "/paired_comparison.json"):
        d = json.loads(Path(path).read_text())
        n += 1
        for i, side in enumerate(("native", "controlled")):
            s = d[side]["surrogate_safety"]
            for k in KEYS:
                (native if i == 0 else controlled)[k] += int(s.get(k, 0) or 0)
            worst["ttc"][i] = min(worst["ttc"][i], s.get("minimum_ttc_seconds") or 1e9)
            worst["drac"][i] = max(worst["drac"][i], s.get("maximum_drac_mps2") or 0.0)
            worst["pet"][i] = min(worst["pet"][i], s.get("minimum_pet_seconds") or 1e9)
    return n, native, controlled, worst


for arg in sys.argv[1:]:
    name, pat = arg.split("=", 1)
    n, a, b, w = table(pat)
    print(f"{name:18s} n{n:4d} crit {a[KEYS[0]]:5d}->{b[KEYS[0]]:5d} icv_crit {a[KEYS[1]]:5d}->{b[KEYS[1]]:5d} "
          f"ttc {a[KEYS[3]]:5d}->{b[KEYS[3]]:5d} drac {a[KEYS[4]]:5d}->{b[KEYS[4]]:5d} pet {a[KEYS[5]]:4d}->{b[KEYS[5]]:4d} "
          f"minTTC {w['ttc'][0]:.2f}->{w['ttc'][1]:.2f} maxDRAC {w['drac'][0]:.2f}->{w['drac'][1]:.2f}")
