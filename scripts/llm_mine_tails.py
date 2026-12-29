#!/usr/bin/env python3
"""Offline LLM mining of ICV regression cards (research aid, never in control).

Stage 1 reads each two-world card from ``scripts/tail_evidence.py`` with no
fixed taxonomy and returns a cause, what changed against native, and a
state-based rule.  Stage 2 clusters those causes.  The output is a list of
hypotheses: each must be checked by statistics or a closed-loop run before
anything changes, and the controller never calls the LLM.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.llm_client import chat_json  # noqa: E402

CONTEXT = """Setting: one unsignalised intersection, major road E-W, minor road N-S (movements such as
N_L = from north turning left, S straight, R right). Connected vehicles (ICV) are planned by a roadside
controller that gives each a time slot with a 2.1-2.2 s separation at conflict points. A planned ICV
drives through at speed once certified. An ICV may be handed back to the SUMO driver model ("deferred"),
after which it uses SUMO's gap acceptance (about 1 s) and obeys right of way. Human vehicles (HDV) are
always SUMO driven. Every vehicle is compared with itself in a paired run with no control ("native").
Acceptance requires each ICV to lose at most 2 s against its own native run."""

CASE = """{context}

Case: subject ICV {movement}, status {status}.
Time loss vs native: {tl:+.1f} s (native time loss {ntl:.1f} s). Waiting vs native: {wd:+.1f} s.
Reached the line: native {la_n}, controlled {la_c}. Entered the junction: native {en}, controlled {ec}.
Planner's binding vehicles while delayed (steps): {binding}

Other vehicles entering around that time. entry = (native -> controlled, shift), speed at entry, and at
the subject's native entry time: distance to line and speed in each world (native / controlled).
{others}

Work out why this ICV lost time compared with native. Answer with JSON only:
{{"cause": "<one sentence>", "key_vehicles": ["<ids>"], "changed_vs_native": "<what differs between the two worlds that matters>",
  "avoidable": "yes|no|unclear", "rule": "<state-based rule the controller could apply, no vehicle IDs, must not reduce any safety margin>",
  "check": "<a statistic on logged data that would confirm or refute this cause>"}}"""

CLUSTER = """{context}

Below are causes given for {n} ICV regressions, one per line with status and size.
{lines}

Group them into at most 7 mechanisms. Answer with JSON only:
{{"mechanisms": [{{"name": "<short>", "description": "<one sentence>", "indices": [<line numbers>],
  "rule": "<state-based controller rule, no vehicle IDs, no reduced safety margin>",
  "check": "<statistic that would confirm or refute it>"}}]}}"""


def fmt(x, digits=1):
    return "-" if x is None else f"{x:.{digits}f}"


def other_line(o: dict) -> str:
    return (
        f"{o['id']} {o['type']} {o['movement']}{' planned' if o['planned'] else ''}: "
        f"entry {fmt(o['entry_native'])}->{fmt(o['entry_controlled'])} ({fmt(o['entry_shift'])}), "
        f"v_in {fmt(o['speed_at_entry_native'])}/{fmt(o['speed_at_entry_controlled'])}, "
        f"at subject time d {fmt(o['dist_at_native_entry_of_subject_native'], 0)}/{fmt(o['dist_at_native_entry_of_subject_controlled'], 0)} "
        f"v {fmt(o['speed_at_native_entry_of_subject_native'])}/{fmt(o['speed_at_native_entry_of_subject_controlled'])}"
    )


def prompt_for(card: dict) -> str:
    others = sorted(card["others"], key=lambda o: abs(o["entry_shift"] or 0.0), reverse=True)[:16]
    others = sorted(others, key=lambda o: o["entry_controlled"] or o["entry_native"] or 0.0)
    return CASE.format(
        context=CONTEXT, movement=card["movement"], status=card["status"], tl=card["time_loss_delta"],
        ntl=card["native_time_loss"], wd=card["waiting_delta"], la_n=fmt(card["line_arrival_native"]),
        la_c=fmt(card["line_arrival_controlled"]), en=fmt(card["entry_native"]), ec=fmt(card["entry_controlled"]),
        binding=json.dumps(card["plan_binding_steps"]) or "{}", others="\n".join(other_line(o) for o in others),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cards", type=Path)
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8848/v1/chat/completions")
    ap.add_argument("--model", default="qwen3-14b-gptq")
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    cards = [json.loads(line) for line in a.cards.open(encoding="utf-8")]
    rng = random.Random(a.seed)
    rng.shuffle(cards)
    chosen = cards[: a.sample]
    extra = {"chat_template_kwargs": {"enable_thinking": True}}

    def ask(card: dict) -> dict:
        t0 = time.time()
        try:
            answer = chat_json(endpoint=a.endpoint, model=a.model, prompt=prompt_for(card), timeout_s=900,
                               max_tokens=a.max_tokens, extra_body=extra)
        except Exception as exc:  # the record keeps the failure
            answer = {"error": repr(exc)}
        return {**{k: card[k] for k in ("pair", "vehicle", "movement", "status", "time_loss_delta", "waiting_delta")},
                "latency_s": round(time.time() - t0, 1), **answer}

    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(ask, chosen))
    good = [r for r in results if "cause" in r]
    print("answers", len(results), "valid", len(good), Counter(r.get("avoidable") for r in good))
    lines = "\n".join(f"{i}. [{r['status'][:12]}, {r['movement']}, {r['time_loss_delta']:+.1f}s] {r['cause']}"[:260] for i, r in enumerate(good))
    clusters = chat_json(endpoint=a.endpoint, model=a.model,
                         prompt=CLUSTER.format(context=CONTEXT, n=len(good), lines=lines), timeout_s=1200,
                         max_tokens=3000, extra_body=extra)
    a.output.write_text(json.dumps({"cases": results, "clusters": clusters}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(clusters, ensure_ascii=False, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
