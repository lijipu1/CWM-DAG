#!/usr/bin/env python3
"""List pairs failing a safety gate, with SUMO emergency-braking events."""
import glob, importlib.util, json, re, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("c", Path(__file__).with_name("compare_paired_runs.py"))
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
for run in sys.argv[1:]:
    for f in sorted(glob.glob(run + "/penetration_*/seed_*/paired_comparison.json")):
        g = json.load(open(f))["supervision_gates"]
        bad = [k for k in c.GATES_SAFETY if not g[k]]
        if bad:
            pair = f.rsplit("/", 1)[0]
            ev = re.findall(r"Vehicle '(\S+)' performs emergency braking on lane '(\S+)'.*wished=([\d.]+).*time=([\d.]+)",
                            open(pair + "/controlled/sumo_stderr.log", errors="ignore").read())
            print(pair.replace("outputs/", ""), bad, ev)
