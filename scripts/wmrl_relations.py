#!/usr/bin/env python3
"""Save the static movement relations of junction 82 (conflict, statutory yield).

Uses the controller's own _JunctionGeometry on the network with a short
libsumo session, so the matrices are those the runtime policy uses.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import libsumo  # noqa: E402

from src.control.conflict_gap_controller import _JunctionGeometry  # noqa: E402
from src.network.runtime_geometry import load_runtime_movement_map  # noqa: E402
from src.wmrl.obs import MOVES, movement_relations  # noqa: E402

net = ROOT / "data/sumo/chongqing_full.net.xml"
mm = load_runtime_movement_map(ROOT / "data/metadata/movement_map.json", net, "82")
libsumo.start(["sumo", "-n", str(net), "--no-step-log", "true", "--begin", "0", "--end", "1"])
try:
    geo = _JunctionGeometry(project_root=ROOT, movement_map=mm, libsumo=libsumo, junction_id="82")
    conflict, yields = movement_relations(geo)
finally:
    libsumo.close()
np.savez(ROOT / "weights/wmrl/relations.npz", conflict=conflict, yields=yields, moves=np.array(MOVES))
print("conflict pairs", int(conflict.sum()), "yield pairs", int(yields.sum()))
for i, m in enumerate(MOVES):
    print(m, "conflicts:", [MOVES[j] for j in np.nonzero(conflict[i])[0]], "yields to:", [MOVES[j] for j in np.nonzero(yields[i])[0]])
