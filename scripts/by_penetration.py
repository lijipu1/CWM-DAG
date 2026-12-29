#!/usr/bin/env python3
"""Paired metrics per penetration: name=dir ... (dir may hold several matrices via glob)."""
import csv, glob, json, re, sys
from collections import defaultdict
for arg in sys.argv[1:]:
    name, pat = arg.split("=", 1)
    t = defaultdict(lambda: defaultdict(float))
    for p in glob.glob(pat + "/penetration_*/seed_*"):
        try:
            d = json.load(open(p + "/paired_comparison.json"))
        except FileNotFoundError:
            continue
        pen = re.search(r"penetration_(\d+)", p).group(1)
        x = t[pen]
        x["pairs"] += 1
        x["pass"] += all(d["supervision_gates"].values())
        for r in csv.DictReader(open(p + "/paired_vehicle_deltas.csv")):
            k = "i" if r["vehicle_type"] == "ICV" else "h"
            dl = float(r["time_loss_delta"])
            x[k + "n"] += 1
            x[k + "tl"] += dl
            x[k + "o2"] += dl > 2
    print(name)
    for pen, x in sorted(t.items()):
        print(f"  p{pen} pairs {int(x['pairs']):3d} pass {int(x['pass']):3d} | ICV n {int(x['in']):5d} dTL {x['itl']/max(1,x['in']):+.3f} >2s {int(x['io2']):4d} ({100*x['io2']/max(1,x['in']):.1f}%) | HDV dTL {x['htl']/max(1,x['hn']):+.3f} >2s {int(x['ho2']):4d} ({100*x['ho2']/max(1,x['hn']):.1f}%)")
