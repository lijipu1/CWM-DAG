#!/usr/bin/env python3
"""Causal-trace-driven operator evolution (CT-NSOE), design time only.

A proposer writes Python for the three operator slots of
``src/control/policy_operators.py``; each candidate passes the sandbox
(AST whitelist + feature-bank preflight) before any simulation, is run on the
stress set (search seeds x 1200/1400 veh/h x p60/p80/p100), scored by the
tail-hinge fitness, and the measured numbers plus two-world causal chains
(``scripts/tail_causal_tracer.py``) go back to the proposer.

Arms with one budget: ``llm`` (local LLM proposer) and ``random`` (random
coefficients in the hand-written operator templates).  The base is the frozen
phase-2 configuration with its hand-written default operators.  Selection
seeds are never shown to a proposer.  The controller never calls a model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tail_causal_tracer import card_text, chains_for_pair  # noqa: E402
from scripts.variant_eval import HINGE_S, HINGE_WEIGHT, run_variant  # noqa: E402
from src.control.llm_client import chat_json  # noqa: E402
from src.control.policy_operators import OperatorError, OperatorSet, preflight, validate_source  # noqa: E402

SEARCH_SEEDS = list(range(1025, 1037))
SELECT_SEEDS = list(range(1037, 1049))
FLOWS = [1400, 1200]
PENETRATIONS = [0.6, 0.8, 1.0]
OUT = ROOT / "outputs" / "operator_search"

VEH_KEYS = {
    "road_major": (0, 1), "turn_left": (0, 1), "turn_straight": (0, 1), "turn_right": (0, 1),
    "icv_share": (0, 1), "distance_m": (0, 150), "speed_mps": (0, 14), "plan_delay_s": (0, 30),
    "proxy_delta_s": (-10, 30), "lane_queue": (0, 8), "conflict_waiters": (0, 6), "conflict_max_wait_s": (0, 60),
    "binding_hdv": (0, 4), "binding_icv": (0, 4), "waiting_s": (0, 60), "entry_speed_mps": (0, 14),
    "stop_required": (0, 1), "followers": (0, 5), "hdv_followers": (0, 5), "plan_entry_in_s": (0, 40),
    "free_flow_entry_in_s": (0, 15),
}
PAIR_KEYS = {"delay_first_s": (0, 20), "delay_second_s": (0, 25), "stops_if_second": (0, 1)}

LANGUAGE = """Operator slots (plain Python; define any subset; missing slots keep the hand-written default):

def synthesize_interaction_features(veh, ego_chain, hdv_wm_quantiles) -> dict[str, float]
    veh: dict of floats (keys below). ego_chain: list (<=5) of {is_icv, gap_m, speed_mps} for vehicles queued
    behind it. hdv_wm_quantiles: list (<=6) of conflicting HDVs {enter_in_s, clear_in_s, speed_mps, distance_m,
    has_priority}, enter/clear from the conformal occupancy world model (seconds from now).
    Returns <=12 new numeric features; they are passed to the priority slot as a_<name> / b_<name> and to the
    modulate slot as `features`.

def compute_dynamic_row_priority(icv_a, icv_b, features) -> (w_a, w_b, order_bias)
    Called only for an ICV-ICV conflict pair whose two orders the planner has already computed exactly:
    icv_b currently goes first; icv_a is delayed. Each dict has the veh keys plus delay_first_s (its delay vs
    free flow if it goes first), delay_second_s (if it goes second), stops_if_second (1 if it would stop).
    The swap (icv_a first) is adopted iff w_a*a.delay_first^2 + w_b*b.delay_second^2 + order_bias
    < w_a*a.delay_second^2 + w_b*b.delay_first^2, and only when hard limits already hold (icv_b loses <= 1.2 s,
    every other vehicle <= 1.0 s, no waiting vehicle pushed over a gap cliff). Weights clamp to [0, 100],
    bias to [-100, 100]. Default: w = 1 + 2*stops_if_second + 0.5*followers, bias 0.

def modulate_pet_and_handback(veh, features, shadow_regret) -> (defer, readmit, pet_extra_s)
    Called every step for every planned ICV (and before re-admitting a handed-back ICV).
    defer=True asks to hand the ICV to SUMO's own driver (refused within 20 m of the line, when certified, or
    when a certified ICV depends on it). readmit=False blocks taking a handed-back ICV back.
    pet_extra_s in [0, 1] is added to its PET margins next step (margins can only grow).
    Default: (False, True, 0.0).

veh keys: """ + ", ".join(VEH_KEYS) + """.
Sandbox: only def statements at top level; allowed: arithmetic, comparisons, if/else, for over range(<=64)
or dict views or inputs (names, x[...], x.get(...)), list/generator/dict comprehensions over the same, dict/list/tuple literals, .get/.items/.keys/.values, min max abs float int bool len round sum any all,
math.sqrt/exp/log/log1p/tanh/atan/floor/ceil/fabs/hypot. No imports, no while, no names starting with "_".
hdv_wm_quantiles and ego_chain are visible only in synthesize_interaction_features; the other slots see
them only through the features it returns. Inputs hold only the keys listed above (read them with .get(key, default)); lists may be empty, so guard
min()/max() over them (e.g. min(xs) if xs else 10.0). Every file is first run on 300 random samples and is
rejected if any slot raises.
Safety is not yours: a vehicle is released from SUMO's right-of-way checks only by the PET + conformal
certificate; your operators only choose orders, hand-backs and extra margin."""

PROPOSE = """You design control operators for a roadside controller at an unsignalised junction (major road E-W,
minor road N-S). Connected vehicles (ICV) get planned slots; human vehicles (HDV) are driven by SUMO.
Goal: no ICV should lose more than 2 s against its own uncontrolled run, while keeping the mean gain.
Fitness (higher is better) = mean ICV time-loss gain (s) - {hw} * sum over ICVs of
(max(0, waiting_delta-{hs})^2 + max(0, timeloss_delta-{hs})^2) / pairs.
Feasibility: safety_fail <= {safety}, icv_crit <= {crit}, icv_improve_pct >= 35, hdv_improve_pct >= 0.

{language}

Known mechanism (measured): a gap lottery. Shifting one planned ICV by about 1 s moves the HDV behind it and
the gaps a waiting minor-road vehicle needs; with probability 6-11 % that vehicle misses its gap and waits
5-20 s more. Two-world causal chains of the worst ICVs follow (fork -> propagation -> cliff -> lock-in).

Base (hand-written defaults): {base}
Best so far: {best}
Attempts so far (oldest first): {history}
Causal chains from the best and the latest evaluation:
{cards}

Propose {count} different operator files. Each must test one idea tied to the chains above; say which number
(fitness, over2, pass) you expect to move. Answer with JSON only:
{{"analysis": "<what the chains and numbers show>",
 "proposals": [{{"name": "<short>", "hypothesis": "<testable>", "code": "<python source>"}}]}}"""


def feature_bank(n: int = 300, seed: int = 0) -> list[dict[str, Any]]:
    rng = random.Random(seed)

    def veh():
        return {k: (float(rng.randint(lo, hi)) if hi == 1 else rng.uniform(lo, hi)) for k, (lo, hi) in VEH_KEYS.items()}

    rows = []
    for _ in range(n):
        a, b = veh(), veh()
        for d in (a, b):
            d.update({k: (float(rng.randint(lo, hi)) if hi == 1 else rng.uniform(lo, hi)) for k, (lo, hi) in PAIR_KEYS.items()})
        chain = [{"is_icv": float(rng.randint(0, 1)), "gap_m": rng.uniform(5, 40), "speed_mps": rng.uniform(0, 14)}
                 for _ in range(rng.randint(0, 5))]
        wm = [{"enter_in_s": rng.uniform(0, 15), "clear_in_s": rng.uniform(1, 20), "speed_mps": rng.uniform(0, 14),
               "distance_m": rng.uniform(0, 120), "has_priority": float(rng.randint(0, 1))} for _ in range(rng.randint(0, 6))]
        rows.append({"veh": a, "other": b, "chain": chain, "wm": wm,
                     "features": {f"a_x{i}": rng.uniform(-5, 5) for i in range(3)}, "regret": rng.uniform(0, 2)})
    return rows


BANK = feature_bank()


def check(code: str) -> dict[str, Any]:
    validate_source(code)
    ops = OperatorSet.from_source(code)
    return preflight(ops, BANK)


def evaluate(tag: str, code: str | None, directory: Path, base_config: Path, seeds: list[int], workers: int,
             keep: bool = False) -> dict[str, Any]:
    run_dir = directory / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    gap = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    gap["plan_log"] = True
    gap["hdv_interval_log"] = False
    if code is not None:
        (run_dir / "operators.py").write_text(code, encoding="utf-8")
        gap["policy_operators_path"] = str((run_dir / "operators.py").resolve())
    config = run_dir / "gap.yaml"
    config.write_text(yaml.safe_dump(gap, sort_keys=False), encoding="utf-8")
    try:
        metrics = run_variant(tag, config, run_dir, seeds, FLOWS, PENETRATIONS, workers)
        metrics["pair_pass"] = {}
        from scripts.llm_rule_search import measure

        metrics["pair_pass"] = measure(run_dir)["pair_pass"]
        pairs = sorted(run_dir.glob("f*/penetration_*/seed_*"))
        ranked = []
        for pair in pairs:
            cards = chains_for_pair(pair, top=2)
            ranked += [(c["time_loss_delta_s"] + c["waiting_delta_s"], c) for c in cards]
        ranked.sort(key=lambda x: -x[0])
        cards = [c for _s, c in ranked[:8]]
        for c in cards:
            c.pop("_ids", None)
        (run_dir / "cards.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cards), encoding="utf-8")
        audit_fields = ("negotiation_swaps", "operator_deferrals", "operator_readmit_vetoes", "readmissions",
                        "cliff_vetoes", "cliff_reliefs", "native_deferrals")
        totals = {k: 0 for k in audit_fields}
        fallbacks = 0
        for pair in pairs:
            audit = json.loads((pair / "controlled/runtime/conflict_gap_audit.json").read_text())
            for k in audit_fields:
                totals[k] += int(audit["audit"].get(k, 0))
            fallbacks += sum((audit.get("operators") or {}).get("fallbacks", {}).values())
        metrics["audit"] = totals
        metrics["operator_fallbacks"] = fallbacks
    finally:
        if not keep:
            for child in run_dir.glob("f*"):
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    return metrics


def feasible(m: dict[str, Any], limits: dict[str, Any]) -> bool:
    return (m["safety_fail"] <= limits["safety_fail"] and m["icv_crit"] <= limits["icv_crit"]
            and m["icv_improve_pct"] >= 35.0 and m["hdv_improve_pct"] >= 0.0)


def rank_key(m: dict[str, Any], limits: dict[str, Any]) -> tuple:
    return (feasible(m, limits), m["fitness"], m["pass"])


def brief(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("fitness", "mean_icv_gain_s", "hinge_per_pair", "worst_icv_regression_s", "pass", "pairs",
            "safety_fail", "over2", "icv_improve_pct", "hdv_improve_pct", "icv_crit", "failing_gates", "audit",
            "operator_fallbacks")
    return {k: m.get(k) for k in keys}


def cards_text(directory: Path, tags: list[str], limit: int = 6) -> str:
    out = []
    for tag in tags:
        path = directory / tag / "cards.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines()[: limit // max(1, len(tags)) + 1]:
            out.append(f"({tag}) " + card_text(json.loads(line)))
    return "\n".join(out[:limit]) or "none"


def random_operator(rng: random.Random) -> str:
    """Random coefficients in the hand-written templates (control arm)."""

    c = [round(rng.uniform(0, 4), 2) for _ in range(4)]
    bias = round(rng.uniform(-3, 3), 2)
    tau = round(rng.uniform(2, 12), 1)
    dist = round(rng.uniform(25, 90), 0)
    pet = round(rng.uniform(0, 0.6), 2)
    share = round(rng.uniform(0.2, 1.0), 2)
    return f'''def compute_dynamic_row_priority(icv_a, icv_b, features):
    def_a = 1.0 + {c[0]} * icv_a.get("stops_if_second", 0.0) + {c[1]} * icv_a.get("followers", 0.0) + {c[2]} * icv_a.get("hdv_followers", 0.0)
    def_b = 1.0 + {c[0]} * icv_b.get("stops_if_second", 0.0) + {c[1]} * icv_b.get("followers", 0.0) + {c[2]} * icv_b.get("hdv_followers", 0.0)
    def_a = def_a + {c[3]} * icv_a.get("waiting_s", 0.0) / 10.0
    return def_a, def_b, {bias}


def modulate_pet_and_handback(veh, features, shadow_regret):
    defer = veh.get("plan_delay_s", 0.0) > {tau} and veh.get("distance_m", 0.0) > {dist} and veh.get("icv_share", 0.0) < {share}
    pet = {pet} if veh.get("conflict_waiters", 0.0) > 0 else 0.0
    return defer, True, pet
'''


def search(a: argparse.Namespace) -> int:
    directory = OUT / a.arm
    directory.mkdir(parents=True, exist_ok=True)
    base_dir = OUT / "base"
    if not (base_dir / "c2" / "metrics.json").exists():
        evaluate("c2", None, base_dir, a.base_config, SEARCH_SEEDS, a.workers)
    base = json.loads((base_dir / "c2" / "metrics.json").read_text())
    limits = {"safety_fail": base["safety_fail"], "icv_crit": int(base["icv_crit"] * 1.05)}
    log_path = directory / "log.jsonl"
    log = [json.loads(x) for x in log_path.open()] if log_path.exists() else []
    rng = random.Random(a.seed + len(log))
    evaluated = sum("metrics" in e for e in log)
    rounds = max((e.get("round", 0) for e in log), default=0)
    while evaluated < a.budget and rounds < a.max_rounds:
        rounds += 1
        count = min(a.batch, a.budget - evaluated)
        if a.arm == "llm":
            done = [e for e in log if "metrics" in e]
            best = max(done, key=lambda e: rank_key(e["metrics"], limits), default=None)
            history = "\n".join(
                json.dumps({"name": e.get("name"), "hypothesis": (e.get("hypothesis") or "")[:160],
                            **({"result": brief(e["metrics"])} if "metrics" in e else {"rejected": e.get("invalid")})},
                           ensure_ascii=False)
                for e in log[-12:]
            ) or "none yet"
            tags = (["base/c2"] if best is None else [f"{a.arm}/{best['tag']}"]) + ([f"{a.arm}/{done[-1]['tag']}"] if done else [])
            prompt = PROPOSE.format(
                hw=HINGE_WEIGHT, hs=HINGE_S, safety=limits["safety_fail"], crit=limits["icv_crit"], language=LANGUAGE,
                base=json.dumps(brief(base)), history=history, count=count,
                best="none yet" if best is None else json.dumps({"name": best["name"], "code": best["code"], **brief(best["metrics"])}),
                cards=cards_text(OUT, tags),
            )
            answer = None
            for attempt in range(60):  # a server outage must not consume rounds
                try:
                    answer = chat_json(endpoint=a.endpoint, model=a.model, prompt=prompt, timeout_s=2400,
                                       max_tokens=a.max_tokens, extra_body={"chat_template_kwargs": {"enable_thinking": True}})
                    break
                except Exception as exc:
                    if "Connection refused" not in repr(exc) and "Connection reset" not in repr(exc):
                        answer = {"error": repr(exc)}
                        break
                    print(f"LLM server unreachable, retry {attempt + 1}/60 in 60 s", flush=True)
                    time.sleep(60)
            if answer is None:
                print("LLM server unreachable for 60 min; stopping", flush=True)
                break
            (directory / "llm_answers.jsonl").open("a", encoding="utf-8").write(json.dumps(answer, ensure_ascii=False) + "\n")
            proposals = [p for p in answer.get("proposals", []) if isinstance(p, dict)][: a.batch]
            if not proposals:
                log.append({"index": len(log), "round": rounds, "invalid": f"no proposals: {str(answer.get('error', ''))[:160]}"})
        else:
            proposals = [{"name": "random", "hypothesis": "random coefficients", "code": random_operator(rng)} for _ in range(count)]
        valid = []
        for p in proposals:
            entry = {"index": len(log), "round": rounds, "name": p.get("name"), "hypothesis": p.get("hypothesis"),
                     "code": str(p.get("code") or ""), "tag": f"e{len(log):03d}"}
            try:
                entry["preflight"] = check(entry["code"])
                valid.append(entry)
            except (OperatorError, Exception) as exc:  # any failure is a rejection, logged
                entry["invalid"] = str(exc)[:240]
            log.append(entry)
        with ThreadPoolExecutor(max(1, len(valid))) as pool:
            futures = [pool.submit(evaluate, e["tag"], e["code"], directory, a.base_config, SEARCH_SEEDS, a.workers) for e in valid]
            for e, f in zip(valid, futures):
                try:
                    e["metrics"] = f.result()
                except Exception as exc:
                    e["invalid"] = f"evaluation failed: {exc!r}"[:240]
        evaluated += sum("metrics" in e for e in valid)
        log_path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in log), encoding="utf-8")
        done = [e for e in log if "metrics" in e]
        top = max(done, key=lambda e: rank_key(e["metrics"], limits), default=None)
        print(f"round {rounds} evaluated {evaluated} invalid {sum('invalid' in e for e in log)} best "
              f"{None if top is None else (top['tag'], top['metrics']['fitness'], top['metrics']['pass'], feasible(top['metrics'], limits))} "
              f"base fitness {base['fitness']} pass {base['pass']}", flush=True)
    print("SEARCHDONE", flush=True)
    return 0


def select(a: argparse.Namespace) -> int:
    base = json.loads((OUT / "base" / "c2" / "metrics.json").read_text())
    limits = {"safety_fail": base["safety_fail"], "icv_crit": int(base["icv_crit"] * 1.05)}
    directory = OUT / "selection"
    candidates: list[tuple[str, str | None]] = [("c2", None)]
    for arm in a.arms:
        log = [json.loads(x) for x in (OUT / arm / "log.jsonl").open()]
        done = sorted((e for e in log if "metrics" in e), key=lambda e: rank_key(e["metrics"], limits), reverse=True)
        candidates += [(f"{arm}_{e['tag']}", e["code"]) for e in done[: a.top]]
    todo = [(t, c) for t, c in candidates if not (directory / t / "metrics.json").exists()]
    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(lambda tc: evaluate(tc[0], tc[1], directory, a.base_config, SELECT_SEEDS, a.workers), todo))
    rows = []
    for tag, code in candidates:
        m = json.loads((directory / tag / "metrics.json").read_text())
        rows.append({"tag": tag, **brief(m), "pair_pass": m.get("pair_pass"), "code": code})
        print(f"{tag:16s} fitness {m['fitness']:+.3f} pass {m['pass']}/{m['pairs']} safety {m['safety_fail']} >2s {m['over2']} "
              f"ICV {m['icv_improve_pct']}% HDV {m['hdv_improve_pct']}% icv_crit {m['icv_crit']}", flush=True)
    (directory / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SELECTDONE", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["llm", "random"])
    ap.add_argument("--select", dest="arms", nargs="+")
    ap.add_argument("--base-config", type=Path, required=True)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8849/v1/chat/completions")
    ap.add_argument("--model", default="qwen3-32b-gptq")
    ap.add_argument("--max-tokens", type=int, default=7000)
    a = ap.parse_args()
    a.base_config = a.base_config.resolve()
    return select(a) if a.arms else search(a)


if __name__ == "__main__":
    raise SystemExit(main())
