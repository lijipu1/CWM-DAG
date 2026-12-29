#!/usr/bin/env python3
"""Which movements bind regressed ICVs of a given movement set (offline)."""
import argparse, collections, csv, glob, json
from pathlib import Path
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("run")
ap.add_argument("--ego", nargs="+", required=True)
ap.add_argument("--threshold", type=float, default=2.0)
a = ap.parse_args()
steps = collections.Counter(); veh = collections.defaultdict(set); dist = collections.defaultdict(list); spd = collections.defaultdict(list)
for pair in sorted(glob.glob(a.run + "/penetration_*/seed_*")):
    rows = list(csv.DictReader(open(pair + "/paired_vehicle_deltas.csv")))
    info = {r["vehicle_id"]: r for r in rows}
    tails = {r["vehicle_id"] for r in rows if r["vehicle_type"] == "ICV" and r["movement_id"] in a.ego and float(r["time_loss_delta"]) > a.threshold}
    if not tails: continue
    for line in open(pair + "/controlled/runtime/plan_log.jsonl"):
        p = json.loads(line)
        if p["vehicle_id"] not in tails or p["planned_entry_time"] - p["free_flow_entry_time"] <= 0.25: continue
        for b in p.get("binding_vehicle_ids", []):
            if b == "__leader__":
                k = "leader"
            else:
                o = info.get(b, {})
                k = o.get("vehicle_type", "?") + ":" + o.get("movement_id", "?")
            k = p["movement_id"] + "<-" + k
            steps[k] += 1; veh[k].add(pair + p["vehicle_id"]); dist[k].append(p["distance_to_stop_line"]); spd[k].append(p["speed"])
for k, n in steps.most_common(16):
    d = sorted(dist[k]); s = sorted(spd[k])
    print(f"{k:22s} steps {n:6d} vehicles {len(veh[k]):4d} dist_med {d[len(d)//2]:6.1f} speed_med {s[len(s)//2]:5.2f}")
