#!/usr/bin/env python3
"""Automatic attribution of ICV regressions over 2 s (offline).

For every ICV whose time loss regressed by more than --threshold against the
native pair, the plan log tells who blocked it while its plan was delayed:
each delayed step is charged to the blocker classes present (HDV, ICV with a
higher statutory class, other ICV) or to "unblocked" (plan delayed with no
recorded blocker).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import glob
import json
from pathlib import Path


def analyse(pair: Path, threshold: float):
    rows = list(csv.DictReader((pair / "paired_vehicle_deltas.csv").open()))
    kinds = {r["vehicle_id"]: r["vehicle_type"] for r in rows}
    tails = {r["vehicle_id"]: r for r in rows if r["vehicle_type"] == "ICV" and float(r["time_loss_delta"]) > threshold}
    if not tails:
        return []
    charges = defaultdict(Counter)
    stats = defaultdict(lambda: {"steps": 0, "stopped": 0, "maxdelay": 0.0, "cert": 0})
    with (pair / "controlled" / "runtime" / "plan_log.jsonl").open() as fh:
        for line in fh:
            if not any(v in line[:120] for v in tails) and '"vehicle_id"' in line[:40]:
                pass
            p = json.loads(line)
            vid = p["vehicle_id"]
            if vid not in tails:
                continue
            delay = p["planned_entry_time"] - p["free_flow_entry_time"]
            s = stats[vid]
            s["steps"] += 1
            s["cert"] += int(p["certificate"])
            s["stopped"] += int(p["speed"] < 0.5)
            s["maxdelay"] = max(s["maxdelay"], delay)
            if delay <= 0.25:
                continue
            blockers = p.get("binding_vehicle_ids", json.loads(p["precedence_vehicle_ids"]))
            classes = {
                "leader" if b == "__leader__" else ("HDV" if kinds.get(b, "HDV") != "ICV" else "ICV")
                for b in blockers
            }
            charges[vid]["+".join(sorted(classes)) or "none"] += 1
            charges[vid]["_steps_delay"] += 0
    out = []
    for vid, r in tails.items():
        c = charges[vid]
        c.pop("_steps_delay", None)
        top = c.most_common(1)[0][0] if c else "undelayed"
        out.append({
            "movement": r["movement_id"], "delta": float(r["time_loss_delta"]), "native": float(r["native_time_loss"]),
            "top": top, "delayed_steps": sum(c.values()), "maxdelay": stats[vid]["maxdelay"],
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = []
    for run in a.runs:
        for pair in sorted(glob.glob(run + "/penetration_*/seed_*")):
            pen = pair.split("penetration_")[1][:3]
            for row in analyse(Path(pair), a.threshold):
                row["pen"] = pen
                rows.append(row)
    print("tails", len(rows), "sum regression", round(sum(r["delta"] for r in rows)))
    for key in ("movement", "pen", "top"):
        table = defaultdict(list)
        for r in rows:
            table[r[key]].append(r["delta"])
        print(f"-- by {key}")
        for k, v in sorted(table.items(), key=lambda kv: -sum(kv[1])):
            print(f"  {k:12s} n={len(v):5d} mean={sum(v)/len(v):6.2f} sum={sum(v):8.1f}")
    bins = Counter()
    for r in rows:
        bins["2-3" if r["delta"] < 3 else "3-5" if r["delta"] < 5 else "5-10" if r["delta"] < 10 else ">10"] += 1
    print("-- size", dict(bins))
    native_free = sum(1 for r in rows if r["native"] < 1.0)
    print("-- native time loss <1 s:", native_free)
    if a.json:
        a.json.write_text(json.dumps(rows) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
