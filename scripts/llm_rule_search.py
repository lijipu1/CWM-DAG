#!/usr/bin/env python3
"""Closed-loop rule search: proposer, then simulator, then numbers back (design time).

Arms share one rule language and one evaluation budget:

* ``llm``: a local LLM proposes rule sets, sees each measured result and every
  earlier attempt, and proposes again.
* ``random``: uniform samples from the same language.
* ``human``: a grid over the hand-derived "do not shift ICVs for little gain" rule.

Proposers see the search seeds only.  The selection seeds are evaluated by
``--select`` and never reach a proposer.  The output is a deterministic rule
file; the controller never calls a model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
import glob
import itertools
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.three_way_report import SAFETY  # noqa: E402
from src.control.llm_client import chat_json  # noqa: E402
from src.control.policy_rules import (  # noqa: E402
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, PolicyRules, RuleError, language_description,
)

SEARCH_SEEDS = list(range(1025, 1037))
SELECT_SEEDS = list(range(1037, 1049))
FLOWS = (1400, 1200)
PENETRATIONS = (0.2, 0.4, 0.6, 0.8)
BASE_CONFIG = ROOT / "configs/conflict_gap/wm_r4b_frozen.yaml"
OUT = ROOT / "outputs/rule_search"
PY = str(Path.home() / ".venvs/v348/bin/python")
MIN_FREE_GB = 50

R4A_EQUIVALENT = [{"name": "any_distance", "when": [{"feature": "proxy_delta_s", "op": ">", "value": 2.0}], "action": "defer"}]


def free_gb() -> int:
    return shutil.disk_usage(ROOT).free // 2**30


def write_configs(rules: list[dict] | None, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    gap = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    gap["plan_log"] = True
    gap["hdv_interval_log"] = False
    if rules:
        path = directory / "rules.yaml"
        path.write_text(yaml.safe_dump({"rules": rules}, sort_keys=False, allow_unicode=True), encoding="utf-8")
        gap["policy_rules_path"] = str(path)
    config = directory / "gap.yaml"
    config.write_text(yaml.safe_dump(gap, sort_keys=False), encoding="utf-8")
    return config


def run_matrix(config: Path, run_dir: Path, seeds: list[int], workers: int) -> None:
    if free_gb() < MIN_FREE_GB:
        raise SystemExit("low disk")
    for flow in FLOWS:
        out = run_dir / f"f{flow}"
        cmd = [PY, "scripts/run_conflict_gap_matrix.py", "--output", str(out), "--gap-config", str(config),
               "--workers", str(workers), "--seeds", *map(str, seeds),
               "--penetrations", *map(str, PENETRATIONS)]
        if flow != 1400:
            cmd += ["--target-flow", str(flow)]
        with (run_dir / f"f{flow}.log").open("w") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def plan_status(pair: Path, wanted: set[str]) -> dict[str, str]:
    last: dict[str, dict] = {}
    with (pair / "controlled" / "runtime" / "plan_log.jsonl").open() as fh:
        for line in fh:
            vid = line[line.find('"vehicle_id": "') + 15:].split('"', 1)[0]
            if vid in wanted:
                last[vid] = json.loads(line)
    out = {}
    for vid in wanted:
        p = last.get(vid)
        if p is None:
            out[vid] = "deferred_at_zone_entry"
        elif not p["inside_conflict_zone"] and p["distance_to_stop_line"] > 2:
            out[vid] = "deferred"
        else:
            out[vid] = "planned"
    return out


def measure(run_dir: Path) -> dict[str, Any]:
    pairs = [Path(p) for p in sorted(glob.glob(str(run_dir / "f*/penetration_*/seed_*")))]
    m: dict[str, Any] = {"pairs": len(pairs), "pass": 0, "safety_fail": 0, "over2": 0, "icv_crit": 0, "crit": 0,
                         "native_icv_crit": 0, "native_crit": 0, "policy_deferrals": 0, "native_deferrals": 0}
    sums = Counter()
    per_pen, gate_fail, tail_kinds = Counter(), Counter(), Counter()
    fired = Counter()
    pair_pass: dict[str, bool] = {}
    for pair in pairs:
        j = json.loads((pair / "paired_comparison.json").read_text(encoding="utf-8"))
        gates = j["supervision_gates"]
        ok = all(gates.values())
        m["pass"] += ok
        pair_pass[f"{pair.parent.parent.name}/{pair.parent.name}/{pair.name}"] = ok
        m["safety_fail"] += any(not gates.get(k, True) for k in SAFETY)
        per_pen[f"{pair.parent.parent.name}_{pair.parent.name[-3:]}"] += ok
        gate_fail.update(k for k, v in gates.items() if not v)
        for side, prefix in ((j["controlled"], ""), (j["native"], "native_")):
            s = side["surrogate_safety"]
            m[prefix + "crit"] += int(s.get("critical_encounter_count", 0) or 0)
            m[prefix + "icv_crit"] += int(s.get("icv_involved_critical_encounter_count", 0) or 0)
        tails = []
        for r in csv.DictReader((pair / "paired_vehicle_deltas.csv").open()):
            kind = "icv" if r["vehicle_type"] == "ICV" else "hdv"
            sums[kind + "_n"] += 1
            sums[kind + "_tl"] += float(r["controlled_time_loss"])
            sums[kind + "_ntl"] += float(r["native_time_loss"])
            if kind == "icv" and max(float(r["time_loss_delta"]), float(r["waiting_time_delta"])) > 2.0:
                tails.append(r)
        m["over2"] += len(tails)
        if tails:
            status = plan_status(pair, {r["vehicle_id"] for r in tails})
            for r in tails:
                mv = r["movement_id"]
                tail_kinds[f"{status[r['vehicle_id']]}/{'major' if mv[0] in 'EW' else 'minor'}/{mv[-1]}"] += 1
        audit = json.loads((pair / "controlled" / "runtime" / "conflict_gap_audit.json").read_text(encoding="utf-8"))
        m["policy_deferrals"] += int(audit["audit"].get("policy_deferrals", 0))
        m["native_deferrals"] += int(audit["audit"].get("native_deferrals", 0))
        fired.update(audit.get("policy_rules", {}))
    m["icv_tl"] = round(sums["icv_tl"] / max(1, sums["icv_n"]), 3)
    m["native_icv_tl"] = round(sums["icv_ntl"] / max(1, sums["icv_n"]), 3)
    m["hdv_tl"] = round(sums["hdv_tl"] / max(1, sums["hdv_n"]), 3)
    m["native_hdv_tl"] = round(sums["hdv_ntl"] / max(1, sums["hdv_n"]), 3)
    m["icv_improve_pct"] = round(100 * (1 - m["icv_tl"] / max(1e-9, m["native_icv_tl"])), 1)
    m["hdv_improve_pct"] = round(100 * (1 - m["hdv_tl"] / max(1e-9, m["native_hdv_tl"])), 1)
    m["pass_by_flow_pen"] = dict(sorted(per_pen.items()))
    m["failing_gates"] = dict(gate_fail.most_common(6))
    m["over2_by_kind"] = dict(tail_kinds.most_common(8))
    m["rules_fired_steps"] = dict(fired)
    m["pair_pass"] = pair_pass
    return m


def evaluate(tag: str, rules: list[dict] | None, directory: Path, seeds: list[int], workers: int, keep: bool = False) -> dict[str, Any]:
    run_dir = directory / tag
    config = write_configs(rules, run_dir)
    t0 = time.time()
    try:
        run_matrix(config, run_dir, seeds, workers)
        metrics = measure(run_dir)
    finally:
        if not keep:  # a run is about 1.5 GB; the metrics are what is kept
            for child in run_dir.glob("f*"):
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
    metrics["seconds"] = round(time.time() - t0)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    return metrics


def feasible(m: dict[str, Any], limits: dict[str, Any]) -> bool:
    return (
        m["safety_fail"] <= limits["safety_fail"]
        and m["icv_crit"] <= limits["icv_crit"]
        and m["icv_improve_pct"] >= 35.0
        and m["hdv_improve_pct"] >= 0.0
    )


def rank_key(m: dict[str, Any], limits: dict[str, Any]) -> tuple:
    return (feasible(m, limits), m["pass"], m["icv_improve_pct"])


def brief(m: dict[str, Any]) -> dict[str, Any]:
    keys = ("pass", "pairs", "safety_fail", "over2", "icv_improve_pct", "hdv_improve_pct", "icv_crit", "crit",
            "policy_deferrals", "native_deferrals", "failing_gates", "over2_by_kind", "rules_fired_steps")
    return {k: m[k] for k in keys}


# ---------------------------------------------------------------- proposers
EVIDENCE = """Measured facts about this controller (do not re-derive them):
1. Gate: an ICV may lose at most 2 s (time loss and waiting) against its own uncontrolled run. One such ICV fails its pair.
   Most failing pairs have only 1-4 such ICVs.
2. Gap lottery, confirmed with a SUMO probe: a planned major-road ICV delayed 1.8 s made a minor vehicle 0.6 s late, so a stopped
   left-turner started 0.6 s late, SUMO's right of way closed as the next vehicle came into range, and it waited 18 s more.
3. Sensitivity with no control benefit at all (1400 veh/h, 48 pairs): randomly delaying 3 / 10 / 30 ICVs by 1 s each leaves
   30 / 9 / 1 pairs passing. Each 1 s timing shift has a 6-11 % chance of creating a >2 s loser, usually over 5 s.
4. Bounded gap donation (a major ICV slowing up to 3 s for a waiter) had no effect: a stopped left turn needs an 8-9 s window.
5. Deferring an ICV (handing it to SUMO) removes the plan's delay for it, but loses part of the mean benefit and raises
   critical encounters, since SUMO accepts about 1 s gaps while the plan keeps 2.1-2.2 s."""

PROPOSE = """You are searching for rules for a roadside controller of an unsignalised junction: major road E-W, minor road N-S.
Connected vehicles (ICV) get planned slots; human vehicles are always driven by SUMO. Each round your rule sets are run in the
simulator and the measured results come back. The baseline already defers an ICV when plan_delay beats the native proxy by 2 s
within 30 m of the line. Your rules add to it.

{evidence}

Rule language (JSON):
{language}

Objective: maximise "pass" (pairs passing every gate) subject to safety_fail <= {safety_fail}, icv_crit <= {icv_crit},
icv_improve_pct >= 35, hdv_improve_pct >= 0. Current best feasible: {best}.

Baseline result: {base}

All attempts so far, oldest first (rules, then measured result):
{history}

Read the numbers before proposing: which feature thresholds moved pass, over2 and icv_crit, and which did not. Do not repeat a
rule set already tried. Each proposal must test a different idea, and its hypothesis must name the number you expect to change.
Answer with JSON only:
{{"analysis": "<what the results above show>",
 "proposals": [{{"name": "<short>", "hypothesis": "<testable, with numbers>", "predicted_pass": <int>,
   "rules": [{{"name": "<short>", "when": [{{"feature": "...", "op": "...", "value": ...}}], "action": "defer"}}]}}]}}
Give exactly {count} proposals."""


def history_text(log: list[dict], limits: dict, limit: int = 14) -> str:
    done = [e for e in log if "metrics" in e]
    done = sorted(done, key=lambda e: rank_key(e["metrics"], limits), reverse=True)[:limit // 2] + done[-(limit // 2):]
    seen, lines = set(), []
    for e in sorted(done, key=lambda e: e["index"]):
        if e["index"] in seen:
            continue
        seen.add(e["index"])
        m = e["metrics"]
        lines.append(json.dumps({"rules": e["rules"], "feasible": feasible(m, limits), "pass": m["pass"], "safety_fail": m["safety_fail"], "over2": m["over2"],
                                 "icv_pct": m["icv_improve_pct"], "hdv_pct": m["hdv_improve_pct"], "icv_crit": m["icv_crit"],
                                 "fails": m["failing_gates"], "over2_kinds": m["over2_by_kind"], "fired": m["rules_fired_steps"]},
                                ensure_ascii=False, separators=(",", ":")))
    bad = [e for e in log if "invalid" in e][-3:]
    lines += [f"REJECTED {e['invalid']}" for e in bad]
    return "\n".join(lines) or "none yet"


def llm_proposals(a: argparse.Namespace, log: list[dict], limits: dict, base: dict, count: int) -> list[dict]:
    feasible_done = [e for e in log if "metrics" in e and feasible(e["metrics"], limits)]
    best = max(feasible_done, key=lambda e: e["metrics"]["pass"], default=None)
    prompt = PROPOSE.format(
        evidence=EVIDENCE, language=language_description(), safety_fail=limits["safety_fail"], icv_crit=limits["icv_crit"],
        best="none yet" if best is None else json.dumps({"rules": best["rules"], "pass": best["metrics"]["pass"]}),
        base=json.dumps(brief(base)), history=history_text(log, limits), count=count,
    )
    answer = chat_json(endpoint=a.endpoint, model=a.model, prompt=prompt, timeout_s=1500, max_tokens=a.max_tokens,
                       extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    (a.dir / "llm_answers.jsonl").open("a", encoding="utf-8").write(json.dumps(answer, ensure_ascii=False) + "\n")
    return [{"name": p.get("name"), "hypothesis": p.get("hypothesis"), "predicted_pass": p.get("predicted_pass"), "rules": p.get("rules")}
            for p in answer.get("proposals", []) if isinstance(p, dict)]


def random_rule_set(rng: random.Random) -> list[dict]:
    rules = []
    for i in range(rng.randint(1, 3)):
        if rng.random() < 0.15:
            when = [{"feature": "road", "op": "in", "value": [rng.choice(CATEGORICAL_FEATURES["road"])]}]
            rules.append({"name": f"r{i}", "when": when, "action": "extra_margin_s", "amount": round(rng.uniform(0.1, 1.0), 1)})
            continue
        when = []
        for name in rng.sample(list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES), rng.randint(1, 3)):
            if name in CATEGORICAL_FEATURES:
                when.append({"feature": name, "op": "in", "value": [rng.choice(CATEGORICAL_FEATURES[name])]})
            else:
                low, high = NUMERIC_FEATURES[name]
                when.append({"feature": name, "op": rng.choice(["<", ">"]), "value": round(rng.uniform(low, high), 1)})
        rules.append({"name": f"r{i}", "when": when, "action": "defer"})
    return rules


def human_grid() -> list[list[dict]]:
    """Do not shift an ICV for little gain: a small planned delay is not worth the lottery risk."""

    grid = []
    for road, tau, proxy in itertools.product((["major"], ["minor"], ["major", "minor"]), (1.5, 2.5, 3.5, 5.0), (None, 2.0, 3.0)):
        rules = [{"name": "small_shift", "when": [{"feature": "road", "op": "in", "value": road},
                                                  {"feature": "plan_delay_s", "op": ">", "value": 0.3},
                                                  {"feature": "plan_delay_s", "op": "<", "value": tau}], "action": "defer"}]
        if proxy is not None:
            rules.append({"name": "minor_far", "when": [{"feature": "road", "op": "in", "value": ["minor"]},
                                                        {"feature": "proxy_delta_s", "op": ">", "value": proxy}], "action": "defer"})
        grid.append(rules)
    random.Random(0).shuffle(grid)
    return grid


def canonical(rules: list[dict]) -> str:
    strip = [{k: v for k, v in r.items() if k != "name"} for r in rules]
    return json.dumps(strip, sort_keys=True)


def search(a: argparse.Namespace) -> int:
    a.dir = OUT / a.arm
    a.dir.mkdir(parents=True, exist_ok=True)
    baselines = OUT / "baselines"
    base_file, r4a_file = baselines / "r4b" / "metrics.json", baselines / "r4a" / "metrics.json"
    if not base_file.exists():
        with ThreadPoolExecutor(2) as pool:
            pool.submit(evaluate, "r4b", None, baselines, SEARCH_SEEDS, a.workers).result()
            pool.submit(evaluate, "r4a", R4A_EQUIVALENT, baselines, SEARCH_SEEDS, a.workers).result()
    base, r4a = json.loads(base_file.read_text()), json.loads(r4a_file.read_text())
    limits = {"safety_fail": r4a["safety_fail"], "icv_crit": r4a["icv_crit"]}
    log_path = a.dir / "log.jsonl"
    log = [json.loads(line) for line in log_path.open(encoding="utf-8")] if log_path.exists() else []
    rng = random.Random(a.seed)
    pool_rules = human_grid() if a.arm == "human" else []
    evaluated = sum("metrics" in e for e in log)
    seen = {canonical(e["rules"]) for e in log if e.get("rules") and "metrics" in e}
    rounds = max((e.get("round", 0) for e in log), default=0)  # a resumed run continues the count
    while evaluated < a.budget and rounds < a.max_rounds:
        rounds += 1
        count = min(a.batch, a.budget - evaluated)
        if a.arm == "llm":
            try:
                proposals = llm_proposals(a, log, limits, base, count)
            except Exception as exc:
                log.append({"index": len(log), "invalid": f"model answer unusable: {exc!r}"[:200]})
                proposals = []
        elif a.arm == "random":
            proposals = [{"name": "random", "rules": random_rule_set(rng)} for _ in range(count)]
        else:
            proposals = [{"name": "grid", "rules": r} for r in pool_rules[evaluated: evaluated + count]]
        valid = []
        for p in proposals[:a.batch]:
            entry = {"index": len(log), "round": rounds, **p}
            try:
                PolicyRules.from_mapping({"rules": p.get("rules")})
                if canonical(p["rules"]) in seen:
                    raise RuleError("duplicate of an earlier rule set")
                seen.add(canonical(p["rules"]))
                valid.append(entry)
            except (RuleError, TypeError, KeyError, AttributeError) as exc:
                entry["invalid"] = str(exc)[:200]
            log.append(entry)
        with ThreadPoolExecutor(max(1, len(valid))) as pool:
            futures = [pool.submit(evaluate, f"e{e['index']:03d}", e["rules"], a.dir, SEARCH_SEEDS, a.workers) for e in valid]
            for e, f in zip(valid, futures):
                e["metrics"] = f.result()
        evaluated += len(valid)
        log_path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in log), encoding="utf-8")
        done = [e for e in log if "metrics" in e]
        top = max(done, key=lambda e: rank_key(e["metrics"], limits), default=None)
        print(f"round {rounds} evaluated {evaluated} invalid {sum('invalid' in e for e in log)}"
              f" best pass {top['metrics']['pass'] if top else None} feasible {feasible(top['metrics'], limits) if top else None}", flush=True)
    print("SEARCHDONE", flush=True)
    return 0


def select(a: argparse.Namespace) -> int:
    limits_src = json.loads((OUT / "baselines/r4a/metrics.json").read_text())
    limits = {"safety_fail": limits_src["safety_fail"], "icv_crit": limits_src["icv_crit"]}
    directory = OUT / "selection"
    candidates = [("r4b", None), ("r4a", R4A_EQUIVALENT)]
    for arm in a.arms:
        log = [json.loads(line) for line in (OUT / arm / "log.jsonl").open(encoding="utf-8")]
        done = sorted((e for e in log if "metrics" in e), key=lambda e: rank_key(e["metrics"], limits), reverse=True)
        candidates += [(f"{arm}_e{e['index']:03d}", e["rules"]) for e in done[: a.top]]
    todo = [(t, r) for t, r in candidates if not (directory / t / "metrics.json").exists()]
    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(lambda c: evaluate(c[0], c[1], directory, SELECT_SEEDS, a.workers), todo))
    rows = []
    for tag, rules in candidates:
        m = json.loads((directory / tag / "metrics.json").read_text())
        rows.append({"tag": tag, **brief(m), "rules": rules})
        print(f"{tag:14s} pass {m['pass']}/{m['pairs']} safety {m['safety_fail']} >2s {m['over2']} ICV {m['icv_improve_pct']}% HDV {m['hdv_improve_pct']}% icv_crit {m['icv_crit']}/{m['native_icv_crit']}", flush=True)
    (directory / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SELECTDONE", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["llm", "random", "human"])
    ap.add_argument("--select", dest="arms", nargs="+", help="arms whose best rule sets go to the selection seeds")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--budget", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-rounds", type=int, default=12)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8849/v1/chat/completions")
    ap.add_argument("--model", default="qwen3-32b-gptq")
    ap.add_argument("--max-tokens", type=int, default=7000)
    a = ap.parse_args()
    return select(a) if a.arms else search(a)


if __name__ == "__main__":
    raise SystemExit(main())
