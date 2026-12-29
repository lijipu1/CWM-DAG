#!/usr/bin/env python3
"""Offline LLM explanation of CGC tail vehicles (research aid, no control).

For the worst ICV regressions of one pair directory, a compact trace (plan
log sampled at 1 s, blocker types/movements, native vs controlled delay) is
sent to a local OpenAI-compatible LLM, which returns a mechanism label from a
fixed taxonomy plus a short explanation.  Vehicle IDs are replaced by
anonymous labels before they reach the model.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.llm_client import chat_json  # noqa: E402

MECHANISMS = {
    "hdv_gap_conservatism": "waits for a gap in an HDV stream that native gap acceptance would take",
    "icv_order_starvation": "kept behind higher-priority ICVs by the statutory order",
    "hdv_took_gap": "a lower-priority HDV entered first (e.g. after the ICV slowed) and the ICV had to yield",
    "yield_chain_wait": "waits for an HDV that itself yields to others",
    "internal_junction_hold": "slow or held inside the junction (left-turn wait position)",
    "approach_slowdown": "planned slow approach / rolling entry costs more than native",
    "other": "none of the above",
}

PROMPT = """You are analysing why one connected vehicle (ICV) was delayed more
under a roadside conflict-point controller than under uncontrolled SUMO
traffic at an unsignalized priority intersection (major road E-W, minor road
N-S; suffix L/S/R = left/straight/right). The controller plans each ICV in
statutory right-of-way order and only lets it enter when every conflicting
vehicle is separated by a 2.1-2.2 s post-encroachment margin; human-driven
vehicles (HDVs) get a robust occupancy interval.

Vehicle: {vehicle}
Delay (time loss, s): uncontrolled {native:.1f}, controlled {controlled:.1f}
Trace sampled every second (time, distance to stop line m, speed m/s,
control mode, planned entry minus free-flow entry s, blocking vehicles):
{trace}

Blocking vehicles and their own delay change (controlled - uncontrolled, s):
{blockers}

Mechanism taxonomy:
{taxonomy}

Answer with JSON only:
{{"mechanism": "<one taxonomy key>", "explanation": "<2-3 sentences in Chinese>",
  "countermeasure": "<1 sentence in Chinese; must not reduce the safety margin>"}}"""


def build_case(pair: Path, row: dict[str, str], plans: list[dict], deltas: dict[str, dict]) -> dict:
    alias: dict[str, str] = {}

    def name(vid: str) -> str:
        if vid not in alias:
            d = deltas.get(vid, {})
            alias[vid] = f"#{len(alias) + 1} {d.get('vehicle_type', '?')} {d.get('movement_id', '?')}"
        return alias[vid]

    name(row["vehicle_id"])
    lines = []
    for p in plans[::5]:
        blockers = [name(b) for b in json.loads(p["precedence_vehicle_ids"])]
        lines.append(
            f"{p['simulation_time']:.0f} d={p['distance_to_stop_line']:.0f} v={p['speed']:.1f} "
            f"{p['control_mode'][:4]} plan_delay={p['planned_entry_time'] - p['free_flow_entry_time']:.1f} "
            f"blockers=[{', '.join(blockers)}]"
        )
    blocker_lines = []
    for vid, label in alias.items():
        if vid == row["vehicle_id"]:
            continue
        d = deltas.get(vid)
        if d:
            blocker_lines.append(f"{label}: {float(d['time_loss_delta']):+.1f}")
    return {
        "vehicle": alias[row["vehicle_id"]],
        "native": float(row["native_time_loss"]),
        "controlled": float(row["controlled_time_loss"]),
        "trace": "\n".join(lines[-40:]),
        "blockers": "\n".join(blocker_lines) or "none",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_dirs", type=Path, nargs="+")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8848/v1/chat/completions")
    parser.add_argument("--model", default="qwen3-14b-gptq")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    taxonomy = "\n".join(f"- {k}: {v}" for k, v in MECHANISMS.items())
    results = []
    for pair in args.pair_dirs:
        rows = list(csv.DictReader((pair / "paired_vehicle_deltas.csv").open(encoding="utf-8")))
        deltas = {r["vehicle_id"]: r for r in rows}
        tails = sorted(
            (r for r in rows if r["vehicle_type"] == "ICV" and float(r["time_loss_delta"]) > 2.0),
            key=lambda r: -float(r["time_loss_delta"]),
        )[: args.top]
        wanted = {r["vehicle_id"] for r in tails}
        plans: dict[str, list[dict]] = {v: [] for v in wanted}
        with (pair / "controlled" / "runtime" / "plan_log.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if any(v in line for v in wanted):
                    p = json.loads(line)
                    if p["vehicle_id"] in wanted:
                        plans[p["vehicle_id"]].append(p)
        for row in tails:
            case = build_case(pair, row, plans[row["vehicle_id"]], deltas)
            answer = chat_json(
                endpoint=args.endpoint,
                model=args.model,
                prompt=PROMPT.format(taxonomy=taxonomy, **case),
                timeout_s=600,
                max_tokens=4096 if args.thinking else 400,
                extra_body={"chat_template_kwargs": {"enable_thinking": bool(args.thinking)}},
            )
            valid = answer.get("mechanism") in MECHANISMS
            results.append(
                {
                    "pair": str(pair),
                    "vehicle_id": row["vehicle_id"],  # offline report only
                    "time_loss_delta": float(row["time_loss_delta"]),
                    "valid_label": valid,
                    **{k: answer.get(k) for k in ("mechanism", "explanation", "countermeasure", "model_latency_s", "completion_tokens")},
                }
            )
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
