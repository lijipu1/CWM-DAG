#!/usr/bin/env python3
"""Offline feasibility of a zone-entry native anchor (step B0; evaluation only).

For every ICV of paired runs: the time it first comes within D m of the stop
line in the native and controlled worlds, and its junction entry time in
both.  Reports whether the zone-entry time is unaffected by control (so an
anchor fixed at that moment refers to the same situation as the native run),
how much of each loser's regression arises inside the zone, and how well
simple predictors of native in-zone time do.  Nothing here is used online.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
import statistics as st


def tracks(path: Path, D: float):
    zone, entry, v_at = {}, {}, {}
    typ = {}
    for r in csv.DictReader(path.open()):
        vid = r["vehicle_id"]
        t = float(r["simulation_time"])
        typ[vid] = r["vehicle_type"]
        d = float(r["distance_to_stop_line"] or -1)
        if vid not in zone and 0 <= d <= D and r["inside_target_junction"] != "True":
            zone[vid] = t
            v_at[vid] = (float(r["speed"]), d, r["movement_id"])
        if vid not in entry and r["inside_target_junction"] == "True":
            entry[vid] = t
    return zone, entry, v_at, typ


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("glob")
    ap.add_argument("--distance", type=float, default=150.0)
    a = ap.parse_args()
    rows = []
    for pair in sorted(glob.glob(a.glob)):
        P = Path(pair)
        zn, en, vn, typ = tracks(P / "native_baseline" / "vehicle_trajectory.csv", a.distance)
        zc, ec, _vc, _ = tracks(P / "controlled" / "vehicle_trajectory.csv", a.distance)
        deltas = {r["vehicle_id"]: max(float(r["time_loss_delta"]), float(r["waiting_time_delta"]))
                  for r in csv.DictReader((P / "paired_vehicle_deltas.csv").open())}
        for vid, t in zn.items():
            if typ.get(vid) != "ICV" or vid not in zc or vid not in en or vid not in ec:
                continue
            rows.append({"pair": pair, "up": zc[vid] - t, "in_n": en[vid] - t, "in_c": ec[vid] - zc[vid],
                         "delta": deltas.get(vid, 0.0), "v": vn[vid][0], "d": vn[vid][1]})
    n = len(rows)
    up = [abs(r["up"]) for r in rows]
    losers = [r for r in rows if r["delta"] > 2.0]
    print(f"ICVs {n}, losers(>2s) {len(losers)} ({100*len(losers)/max(n,1):.2f}%)")
    print(f"|zone-entry shift| median {st.median(up):.2f} s, p95 {sorted(up)[int(.95*n)]:.2f}, share <0.2 s {sum(x<0.2 for x in up)/n:.3f}")
    if losers:
        share_in = [ (r["in_c"]-r["in_n"]) / max(r["delta"],1e-6) for r in losers]
        print(f"losers: zone-entry shift median {st.median([r['up'] for r in losers]):.2f} s; "
              f"in-zone extra (ctrl-native in-zone time) median {st.median([r['in_c']-r['in_n'] for r in losers]):.2f} s; "
              f"share of losers with upstream shift >1 s {sum(r['up']>1 for r in losers)/len(losers):.2f}")
    ff = [r["in_n"] - r["d"] / max(r["v"], 1.0) for r in rows]
    print(f"native in-zone time minus free-flow d/v: median {st.median(ff):.2f} s, p90 {sorted(ff)[int(.9*n)]:.2f}, p99 {sorted(ff)[int(.99*n)]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
