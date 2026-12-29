#!/usr/bin/env python3
"""
Complete the full 40-cell (80-scenario: Zone I + Zone III, seeds 42 & 73) x 12-method
feasible-domain benchmark (960 total episodes) by running the 392 missing episodes under
exact frozen Stage 13 physics, models, routes, HBEFA3 emissions, FCD jerk/harsh-braking,
and geometry-validated Any-3 safety measurements.

Reuses the 568 already-verified Stage 13 episodes in outputs/stage13_trc/canonical (552)
and outputs/stage13_trc/representative (16) read-only, and writes the 392 new episodes to
outputs/stage13_trc/feasible80_ext/{case_name}/{method}/.
"""
import argparse
import ctypes
import fcntl
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.stage13_common import (
    EVIDENCE,
    OUT,
    PYTHON,
    SOURCE,
    available_memory_kb,
    case_name,
    environment,
    protect_inputs,
    sha,
    write,
)

SOTA = (
    "NonCoop-Rule", "Signal-Control", "Max-Pressure", "VTL-Phase",
    "FCFS-AIM", "VP-DFST", "PPO", "MAPPO",
    "SAC", "DreamerV3-Actor", "CGC-Statutory", "CWM-DAG",
)
FLOWS = tuple(range(800, 3001, 200))
PENS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
SEEDS = (42, 73)


def compute_feasible_80():
    s12 = json.loads((SOURCE / "stage12_evidence/trc_stage12_master_results.json").read_text())
    cells = {(r["flow"], r["penetration"]): r for r in s12["regime"]["cells"]}
    feasible_cells = []
    for q in FLOWS:
        p_star = None
        for idx, p in enumerate(PENS):
            ok = True
            for k in range(idx, len(PENS)):
                m = cells[(q, PENS[k])]["means"]
                if not (
                    m["CWM-DAG"]["waiting_time"] < min(m["Signal-Control"]["waiting_time"], m["Max-Pressure"]["waiting_time"])
                    and m["CWM-DAG"]["time_loss"] < min(m["Signal-Control"]["time_loss"], m["Max-Pressure"]["time_loss"])
                ):
                    ok = False
                    break
            if ok:
                p_star = p
                break
        for p in PENS:
            if q <= 1600 or (p_star is not None and p >= p_star):
                feasible_cells.append((q, p))
    assert len(feasible_cells) == 40, f"Expected 40 feasible cells, got {len(feasible_cells)}"
    scenarios = [(q, p, s) for (q, p) in feasible_cells for s in SEEDS]
    assert len(scenarios) == 80
    return feasible_cells, scenarios


def existing_episode_dir(case, method):
    cn = case_name(case)
    for grp in ("canonical", "representative", "feasible80_ext"):
        d = OUT / grp / cn / method
        if (d / "complete.json").exists() and (d / "metrics.json").exists():
            return grp, d
    return None, None


def pending_jobs():
    _, scenarios = compute_feasible_80()
    jobs = []
    for m in SOTA:
        for case in scenarios:
            grp, _ = existing_episode_dir(case, m)
            if grp is not None:
                continue
            job = dict(
                group="feasible80_ext",
                method=m,
                case=list(case),
                emissions=True,
                id=f"feasible80_ext/{case[0]}_{case[1]}_{case[2]}/{m}",
            )
            jobs.append(job)
    return jobs


def safe_memory_gate(min_avail_gib=24.0):
    while available_memory_kb() < int(min_avail_gib * 1024 * 1024):
        time.sleep(3)


def load_dreamer_cpu(out_dir):
    from src.wmrl.dreamer_joint import make_agent
    from scripts.wmrl_train_dreamer_joint import agent_config, load_checkpoint

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = agent_config(
        dict(model_seed=1001, batch_size=4, batch_length=32, gate_enabled=False, evaluation_action="sample"),
        out,
    )
    c = c.update({"jax.platform": "cpu"})
    agent = make_agent(c)
    load_checkpoint(agent, ROOT / "outputs/stage2_scorer/production_checkpoint.pkl")
    return agent


def worker_main(jobs_path):
    environment(None)
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    protect_inputs()

    from scripts.stage13_benchmark import run_unlocked

    jobs = json.loads(Path(jobs_path).read_text())
    ranker = None
    learners = {}
    dreamer_agent = None
    dreamer_action_counter = None

    for idx, job in enumerate(jobs, 1):
        case = tuple(job["case"])
        method = job["method"]
        grp, _ = existing_episode_dir(case, method)
        if grp is not None:
            continue

        safe_memory_gate(24.0)

        key = f"feasible80_ext/{case_name(case)}/{method}"
        lock_path = OUT / "episode_locks" / hashlib.sha256(key.encode()).hexdigest()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock_f:
            try:
                fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue

            if existing_episode_dir(case, method)[0] is not None:
                continue

            try:
                current_ranker = None
                current_learner = None
                current_policy = None

                if method == "CWM-DAG":
                    if ranker is None:
                        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
                        frozen = json.loads((ROOT / "stage8_evidence/frozen_before_eval.json").read_text())["checkpoint"]
                        ranker = LiveDreamerRanker(
                            Path(frozen["path"]),
                            OUT / "model_runtime",
                            platform="cpu",
                            expected_sha256=frozen["sha256"],
                        )
                    current_ranker = ranker

                elif method in ("PPO", "MAPPO", "SAC"):
                    import jax
                    jax.config.update("jax_transfer_guard", "allow")
                    from src.baselines.rl_marl_baselines import Learner
                    if method not in learners:
                        item = Learner(
                            method, seed=2101, require_gpu=False,
                            diagnostic_dir=OUT / "policy_runtime" / method,
                        )
                        item.load(SOURCE / "stage12_evidence/rl_training" / method / "checkpoint.pkl")
                        learners[method] = item
                    current_learner = learners[method]

                elif method == "DreamerV3-Actor":
                    from src.wmrl.dreamer_traffic import TrafficPolicy
                    if dreamer_agent is None:
                        dreamer_agent = load_dreamer_cpu(OUT / "policy_runtime/DreamerV3-Actor")
                        dreamer_action_counter = int(dreamer_agent.n_actions)
                    with dreamer_agent.n_actions.lock:
                        dreamer_agent.n_actions.value = dreamer_action_counter
                    current_policy = TrafficPolicy(dreamer_agent, zero=False, mode="eval")

                t0 = time.time()
                res = run_unlocked(job, ranker=current_ranker, learner=current_learner, policy=current_policy)
                dt = time.time() - t0
                print(
                    f"[DONE {idx}/{len(jobs)}] {case_name(case)} {method} | "
                    f"{dt:.1f}s | comp={res['completed']}/{res['generated_population']} | "
                    f"W={res['All']['waiting_time']:.2f}s | icv_col={res['icv_collisions']}",
                    flush=True,
                )
            except Exception as e:
                import traceback
                traceback.print_exc()
                write(
                    OUT / "feasible80_ext" / case_name(case) / method / "worker_error.json",
                    dict(error=repr(e), job=job),
                )
            finally:
                gc.collect()
                try:
                    ctypes.CDLL(None).malloc_trim(0)
                except Exception:
                    pass


def launch_all():
    jobs = pending_jobs()
    print(f"Total pending feasible80_ext jobs: {len(jobs)}", flush=True)
    if not jobs:
        print("All 960 feasible-domain episodes are already complete!", flush=True)
        return

    # Group cleanly by model family to minimize RAM and balance wall-clock time across 14 workers
    by_method = {}
    for j in jobs:
        by_method.setdefault(j["method"], []).append(j)

    # Sort each method's jobs slowest-first (higher flow first) for optimal load balancing
    for m in by_method:
        by_method[m].sort(key=lambda j: (-j["case"][0], -j["case"][1], j["case"][2]))

    buckets = {}

    # 8 pure-CPU SUMO workers: interleave VP-DFST, VTL-Phase, FCFS-AIM, CGC-Statutory, and fast baselines evenly
    pure_methods = ["VP-DFST", "VTL-Phase", "FCFS-AIM", "CGC-Statutory", "NonCoop-Rule", "Signal-Control", "Max-Pressure"]
    pure_queue = []
    for m in pure_methods:
        pure_queue.extend(by_method.get(m, []))
    for i in range(8):
        shard = pure_queue[i::8]
        if shard:
            buckets[f"pure_cpu_{i}"] = shard

    # 2 workers for CWM-DAG (LiveDreamerRanker CPU)
    cwm = by_method.get("CWM-DAG", [])
    for i in range(2):
        shard = cwm[i::2]
        if shard:
            buckets[f"cwmdag_cpu_{i}"] = shard

    # 2 workers for DreamerV3-Actor (DreamerV3 CPU)
    drm = by_method.get("DreamerV3-Actor", [])
    for i in range(2):
        shard = drm[i::2]
        if shard:
            buckets[f"dreamer_cpu_{i}"] = shard

    # 2 workers for PPO + MAPPO + SAC (lightweight Flax MLPs on CPU)
    rl_jobs = by_method.get("PPO", []) + by_method.get("MAPPO", []) + by_method.get("SAC", [])
    for i in range(2):
        shard = rl_jobs[i::2]
        if shard:
            buckets[f"rl_cpu_{i}"] = shard

    job_dir = OUT / "feasible80_jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        JAX_PLATFORMS="cpu",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        STAGE11_COMPACT_NATIVE_SSM="1",
    )
    compact_so = OUT / "compact_ssm.so"
    if compact_so.exists():
        # Must use /proc/self/cwd/... because LD_PRELOAD splits paths on whitespace ("One Touch")!
        env["LD_PRELOAD"] = "/proc/self/cwd/outputs/stage13_trc/compact_ssm.so"

    procs = []
    for name, shard in buckets.items():
        jpath = job_dir / f"{name}.json"
        write(jpath, shard)
        lpath = job_dir / f"{name}.log"
        log_f = lpath.open("a")
        cmd = [PYTHON, "-u", "-B", str(Path(__file__).resolve()), "--worker", str(jpath)]
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((name, p, len(shard), log_f))
        print(f"Started worker {name:16s} | pid={p.pid} | jobs={len(shard)}", flush=True)

    # Monitor until all workers complete
    t_start = time.time()
    while True:
        alive_cnt = sum(1 for _, p, _, _ in procs if p.poll() is None)
        done_now = 960 - len(pending_jobs())
        avail_gib = available_memory_kb() / (1024 ** 2)
        elapsed_min = (time.time() - t_start) / 60.0
        print(
            f"[PROGRESS {elapsed_min:5.1f} min] {done_now}/960 complete | "
            f"alive_workers={alive_cnt}/{len(procs)} | avail_ram={avail_gib:.1f} GiB",
            flush=True,
        )
        if alive_cnt == 0:
            break
        time.sleep(30)

    for name, p, _, log_f in procs:
        log_f.close()
        if p.returncode != 0:
            print(f"[WARN] Worker {name} exited with code {p.returncode}", flush=True)

    rem = pending_jobs()
    print(f"Finished batch! Remaining pending jobs: {len(rem)}", flush=True)
    if rem:
        sys.exit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    args = parser.parse_args()
    if args.worker:
        worker_main(args.worker)
    else:
        launch_all()
