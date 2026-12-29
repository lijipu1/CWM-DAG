#!/usr/bin/env python3
"""Two-world causal divergence chains for the worst ICVs of a pair (offline).

For each of the worst ``--top`` ICVs (by max of time-loss and waiting delta
against its own native run) the native and controlled trajectories are
aligned and four links are extracted:

1. fork: the earliest planned ICV whose junction entry moved by >= 0.4 s,
   with its planned delay and what bound it at that moment (plan log);
2. propagation: vehicles queued behind the fork vehicle that entered later
   than in native;
3. cliff: the gap between priority-stream entries around the subject's native
   entry slot, native versus controlled, compared with the PET;
4. lock-in: how long the subject waited in the controlled world and how many
   priority-stream vehicles entered meanwhile.

Priority streams use the movement rules of this junction (major E-W over
minor N-S; a left turn yields to the opposing straight and right turn), which
is an approximation of SUMO's link foes.  Vehicle IDs never leave this file:
cards use v0, v1, ... labels.  The output is evidence for a design-time
proposer, never input to control.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

PET_S = 2.1
FORK_SHIFT_S = 0.4


def load_tracks(path: Path) -> dict[str, list[tuple]]:
    tracks: dict[str, list[tuple]] = defaultdict(list)
    with path.open() as fh:
        for r in csv.DictReader(fh):
            tracks[r["vehicle_id"]].append((
                float(r["simulation_time"]), r["lane_id"], float(r["distance_to_stop_line"] or -1.0),
                float(r["speed"]), r["vehicle_type"], r["inside_target_junction"] == "True", r["movement_id"],
            ))
    return tracks


def entry(rows: list[tuple]) -> float | None:
    return next((x[0] for x in rows if x[5]), None)


def line_arrival(rows: list[tuple]) -> float | None:
    for t, _lane, d, v, _ty, inside, _m in rows:
        if inside:
            return t
        if 0.0 <= d <= 15.0 and v < 2.0:
            return t
    return None


def must_yield(subject: str, other: str) -> bool:
    """Approximate SUMO priority at junction 82: does ``subject`` yield to ``other``?"""

    sa, st = subject[0], subject[-1]
    oa, ot = other[0], other[-1]
    if sa == oa:
        return False
    major = lambda a: a in "EW"  # noqa: E731
    opposite = {"E": "W", "W": "E", "N": "S", "S": "N"}
    if major(sa) and not major(oa):
        return False
    if not major(sa) and major(oa):
        return True
    # same road class: a left turn yields to the opposing straight / right turn
    return st == "L" and oa == opposite[sa] and ot in "SR"


def plan_rows(pair: Path, wanted: set[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    path = pair / "controlled" / "runtime" / "plan_log.jsonl"
    if not path.exists():
        return out
    with path.open() as fh:
        for line in fh:
            vid = line[line.find('"vehicle_id": "') + 15:].split('"', 1)[0]
            if vid in wanted:
                out[vid].append(json.loads(line))
    return out


def chains_for_pair(pair: Path, top: int = 5, threshold: float = 2.0) -> list[dict]:
    deltas = list(csv.DictReader((pair / "paired_vehicle_deltas.csv").open()))
    worst = sorted(
        (r for r in deltas if r["vehicle_type"] == "ICV"
         and max(float(r["time_loss_delta"]), float(r["waiting_time_delta"])) > threshold),
        key=lambda r: -max(float(r["time_loss_delta"]), float(r["waiting_time_delta"])),
    )[:top]
    if not worst:
        return []
    native = load_tracks(pair / "native_baseline" / "vehicle_trajectory.csv")
    ctrl = load_tracks(pair / "controlled" / "vehicle_trajectory.csv")
    entries = {v: (entry(native.get(v, [])), entry(rows)) for v, rows in ctrl.items()}
    movement = {v: rows[0][6] for v, rows in ctrl.items() if rows}
    vtype = {v: rows[0][4] for v, rows in ctrl.items() if rows}
    lane0 = {v: next((x[1] for x in rows if not x[5]), None) for v, rows in ctrl.items()}
    cards = []
    for r in worst:
        subject = r["vehicle_id"]
        en, ec = entries.get(subject, (None, None))
        if en is None or ec is None:
            continue
        mv = movement[subject]
        labels: dict[str, str] = {}

        def label(vid: str) -> str:
            return labels.setdefault(vid, f"v{len(labels)}")

        label(subject)
        window = [v for v, (n, c) in entries.items()
                  if v != subject and n is not None and c is not None and en - 20.0 <= min(n, c) <= ec + 1.0]
        planned = plan_rows(pair, set(window) | {subject})
        # 1. fork: earliest planned ICV whose entry moved
        movers = sorted(
            (entries[v][0], v) for v in window
            if v in planned and abs(entries[v][1] - entries[v][0]) >= FORK_SHIFT_S
        )
        # Prefer the most recent mover before the subject's native slot that is
        # on a stream the subject yields to, or ahead of it in its own lane.
        relevant = [
            (t, v) for t, v in movers
            if t <= en + 2.0 and (must_yield(mv, movement.get(v, "XX")) or lane0.get(v) == lane0.get(subject))
        ]
        if relevant:
            movers = [relevant[-1]]
        fork = None
        if movers:
            _t, fv = movers[0]
            rows = planned[fv]
            peak = max(rows, key=lambda x: x["planned_entry_time"] - x["free_flow_entry_time"])
            fork = {
                "vehicle": label(fv), "type": vtype[fv], "movement": movement[fv],
                "entry_native": round(entries[fv][0], 1), "entry_controlled": round(entries[fv][1], 1),
                "shift_s": round(entries[fv][1] - entries[fv][0], 1),
                "max_planned_delay_s": round(peak["planned_entry_time"] - peak["free_flow_entry_time"], 1),
                "at_time": peak["simulation_time"], "at_distance_m": round(peak["distance_to_stop_line"], 1),
                "bound_by": [label(b) if b in entries else b for b in peak.get("binding_vehicle_ids", [])][:4],
                "bound_by_types": [vtype.get(b, "leader") for b in peak.get("binding_vehicle_ids", [])][:4],
            }
        # 2. propagation behind the fork vehicle (same approach lane, entered after it)
        propagation = []
        if fork is not None:
            fv = movers[0][1]
            for v in window:
                if v == fv or lane0.get(v) != lane0.get(fv):
                    continue
                n, c = entries[v]
                if n > entries[fv][0] and c - n >= 0.3:
                    propagation.append({"vehicle": label(v), "type": vtype[v], "movement": movement[v],
                                        "entry_native": round(n, 1), "shift_s": round(c - n, 1)})
            propagation = sorted(propagation, key=lambda x: x["entry_native"])[:4]
        # 3. cliff: priority-stream gap around the subject's native slot
        foes = [v for v in entries if v != subject and must_yield(mv, movement.get(v, "XX"))
                and entries[v][0] is not None and entries[v][1] is not None]

        def gap_around(world: int, t: float) -> tuple[float | None, float | None, list[str]]:
            times = sorted((entries[v][world], v) for v in foes)
            before = [x for x in times if x[0] <= t]
            after = [x for x in times if x[0] > t]
            if not before or not after:
                return None, None, []
            return before[-1][0], after[0][0], [before[-1][1], after[0][1]]

        nb, na, nv = gap_around(0, en)
        cb, ca, cv = gap_around(1, en)
        cliff = {
            "subject_native_entry": round(en, 1),
            "native_gap_s": None if nb is None else round(na - nb, 1),
            "controlled_gap_s": None if cb is None else round(ca - cb, 1),
            "native_gap_vehicles": [label(v) for v in nv], "controlled_gap_vehicles": [label(v) for v in cv],
            "pet_s": PET_S,
        }
        # 4. lock-in
        la_c = line_arrival(ctrl[subject]) or ec
        passed = sorted(entries[v][1] for v in foes if la_c <= entries[v][1] <= ec)
        status = "planned"
        rows = planned.get(subject, [])
        if rows and rows[-1]["distance_to_stop_line"] > 2 and not rows[-1]["inside_conflict_zone"]:
            status = f"handed_back_at_{round(rows[-1]['distance_to_stop_line'])}m"
        elif not rows:
            status = "handed_back_before_planning"
        cards.append({
            "pair": str(pair), "subject": label(subject), "movement": mv, "status": status,
            "time_loss_delta_s": round(float(r["time_loss_delta"]), 1),
            "waiting_delta_s": round(float(r["waiting_time_delta"]), 1),
            "entry_native": round(en, 1), "entry_controlled": round(ec, 1),
            "fork": fork, "propagation": propagation, "cliff": cliff,
            "lock_in": {"line_arrival_controlled": round(la_c, 1), "waited_s": round(ec - la_c, 1),
                        "priority_entries_while_waiting": len(passed)},
            "_ids": {lab: vid for vid, lab in labels.items()},
        })
    return cards


def card_text(card: dict) -> str:
    """Compact text for a proposer (no real vehicle IDs)."""

    lines = [f"[subject {card['subject']} {card['movement']} ({card['status']}): time loss "
             f"{card['time_loss_delta_s']:+.1f} s, waiting {card['waiting_delta_s']:+.1f} s vs native; "
             f"entry {card['entry_native']} -> {card['entry_controlled']}]"]
    f = card["fork"]
    if f:
        lines.append(f"1 fork: {f['type']} {f['vehicle']} {f['movement']} planned up to {f['max_planned_delay_s']} s "
                     f"late (at {f['at_distance_m']} m, bound by {', '.join(f'{a}:{b}' for a, b in zip(f['bound_by'], f['bound_by_types'])) or 'nothing logged'}); "
                     f"entry {f['entry_native']} -> {f['entry_controlled']} ({f['shift_s']:+.1f} s)")
    else:
        lines.append("1 fork: no planned ICV in the window moved by 0.4 s or more")
    if card["propagation"]:
        lines.append("2 propagation: " + "; ".join(
            f"{p['type']} {p['vehicle']} {p['movement']} {p['shift_s']:+.1f} s" for p in card["propagation"]))
    c = card["cliff"]
    lines.append(f"3 cliff: priority-stream gap around the subject's native slot {c['native_gap_s']} s native -> "
                 f"{c['controlled_gap_s']} s controlled (needs about PET {c['pet_s']} s plus clearing)")
    lk = card["lock_in"]
    lines.append(f"4 lock-in: waited {lk['waited_s']} s at the line; {lk['priority_entries_while_waiting']} "
                 f"priority-stream vehicles entered meanwhile")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs", type=Path, nargs="+")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    cards = [c for p in a.pairs for c in chains_for_pair(p, a.top, a.threshold)]
    a.output.write_text("".join(json.dumps(c) + "\n" for c in cards), encoding="utf-8")
    print("cards", len(cards))
    for c in cards[:3]:
        print(card_text(c), "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
