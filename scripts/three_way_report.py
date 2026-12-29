#!/usr/bin/env python3
"""Native vs original model vs candidate on identical demand (offline report).

Each --set is ``label:glob_a:glob_b`` (glob of pair directories).  Pairs are
matched by (penetration, seed); a pair enters the table only if both sides
have the same native result vehicle by vehicle, otherwise it is refused and
listed.  All numbers are defined identically for every controller: means over
vehicles of the pooled pairs, symmetric SSM counts, original gates as stored.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
import re

SAFETY = (
    "collision_noninferiority", "teleport_noninferiority", "control_relevant_overlap_free",
    "emergency_braking_noninferiority", "trajectory_emergency_deceleration_noninferiority",
    "completion_noninferiority",
)


def key(path: str) -> tuple[str, str]:
    return re.search(r"penetration_(\d+)", path).group(1), re.search(r"seed_(\d+)", path).group(1)


def load(pair: Path) -> dict:
    rows = list(csv.DictReader((pair / "paired_vehicle_deltas.csv").open(encoding="utf-8")))
    return {"rows": rows, "cmp": json.loads((pair / "paired_comparison.json").read_text(encoding="utf-8"))}


def same_native(a: dict, b: dict) -> bool:
    na = {r["vehicle_id"]: (r["native_time_loss"], r["native_waiting_time"]) for r in a["rows"]}
    nb = {r["vehicle_id"]: (r["native_time_loss"], r["native_waiting_time"]) for r in b["rows"]}
    return na == nb


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(items: list[dict]) -> dict:
    out: dict = {"pairs": len(items), "gates_all": 0, "safety_gate_fail": 0}
    for kind, match in (("icv", lambda r: r["vehicle_type"] == "ICV"), ("hdv", lambda r: r["vehicle_type"] != "ICV"), ("all", lambda r: True)):
        rows = [r for it in items for r in it["rows"] if match(r)]
        out[kind] = {
            "n": len(rows),
            "native_tl": mean([float(r["native_time_loss"]) for r in rows]),
            "tl": mean([float(r["controlled_time_loss"]) for r in rows]),
            "native_wait": mean([float(r["native_waiting_time"]) for r in rows]),
            "wait": mean([float(r["controlled_waiting_time"]) for r in rows]),
            "over2": sum(float(r["time_loss_delta"]) > 2.0 for r in rows),
            "max_reg": max((float(r["time_loss_delta"]) for r in rows), default=0.0),
        }
    native_ssm: dict = {}
    ctrl_ssm: dict = {}
    for it in items:
        gates = it["cmp"]["supervision_gates"]
        out["gates_all"] += all(gates.values())
        out["safety_gate_fail"] += any(not gates.get(k, True) for k in SAFETY)
        for side, store in (("native", native_ssm), ("controlled", ctrl_ssm)):
            s = it["cmp"][side]["surrogate_safety"]
            for k in ("critical_encounter_count", "icv_involved_critical_encounter_count"):
                store[k] = store.get(k, 0) + int(s.get(k, 0) or 0)
            store["min_ttc"] = min(store.get("min_ttc", 1e9), s.get("minimum_ttc_seconds") or 1e9)
            store["max_drac"] = max(store.get("max_drac", 0.0), s.get("maximum_drac_mps2") or 0.0)
    out["native_ssm"], out["ssm"] = native_ssm, ctrl_ssm
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", action="append", required=True, dest="sets")
    ap.add_argument("--names", default="V348,candidate")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    na, nb = a.names.split(",")
    report = {}
    pool: dict[str, list] = {na: [], nb: []}
    for spec in a.sets:
        label, ga, gb = spec.split(":")
        pa = {key(p): Path(p) for p in glob.glob(ga) if (Path(p) / "paired_comparison.json").is_file()}
        pb = {key(p): Path(p) for p in glob.glob(gb) if (Path(p) / "paired_comparison.json").is_file()}
        A, B, refused, missing = [], [], [], sorted(set(pa) ^ set(pb))
        for k in sorted(set(pa) & set(pb)):
            x, y = load(pa[k]), load(pb[k])
            if same_native(x, y):
                A.append(x)
                B.append(y)
            else:
                refused.append(k)
        pool[na] += A
        pool[nb] += B
        report[label] = {na: summarize(A), nb: summarize(B), "refused": refused, "unmatched": missing}
    report["ALL"] = {na: summarize(pool[na]), nb: summarize(pool[nb]), "refused": [], "unmatched": []}
    for label, r in report.items():
        x, y = r[na], r[nb]
        print(f"\n== {label}: {x['pairs']} pairs; refused {len(r['refused'])}; unmatched {len(r['unmatched'])}")
        for kind in ("icv", "hdv", "all"):
            n = x[kind]
            print(f"  {kind.upper()} TL native {n['native_tl']:.2f} | {na} {n['tl']:.2f} ({100*(n['tl']/n['native_tl']-1):+.1f}%) | "
                  f"{nb} {y[kind]['tl']:.2f} ({100*(y[kind]['tl']/n['native_tl']-1):+.1f}%)   "
                  f"wait {n['native_wait']:.2f} | {n['wait']:.2f} | {y[kind]['wait']:.2f}   >2s {n['over2']} | {y[kind]['over2']}  max {n['max_reg']:.1f} | {y[kind]['max_reg']:.1f}")
        for name, s in ((na, x), (nb, y)):
            print(f"  {name}: all gates {s['gates_all']}/{s['pairs']}, safety-gate fail {s['safety_gate_fail']}, crit {s['native_ssm']['critical_encounter_count']}->{s['ssm']['critical_encounter_count']}, "
                  f"icv crit {s['native_ssm']['icv_involved_critical_encounter_count']}->{s['ssm']['icv_involved_critical_encounter_count']}, minTTC {s['ssm']['min_ttc']:.2f}, maxDRAC {s['ssm']['max_drac']:.2f}")
    if a.json:
        a.json.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
