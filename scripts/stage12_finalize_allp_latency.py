"""Complete all-p signal-outperformance SOTA cells (for Fig. 6) and isolated warm-run latency.

Strictly preserves every file in stage12_evidence/frozen_before_eval.json, never uses GPU 0,
sets oom_score_adj=800, and enforces a >=30 GiB host RAM guardrail while running at low concurrency.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue, Empty
import argparse, gc, json, os, subprocess, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import stage11_resources
from scripts.stage12_benchmark import OUT, EVIDENCE, case_name, sha, write

# Safe guardrail for low-concurrency (<=4 workers) and single-process isolated latency
# when other users share the workstation (~45 GiB available, single worker uses ~1.5 GiB).
SAFE_MIN_AVAILABLE_KB = 30_000_000
GPU_DEVICE = 2  # Never touch GPU 0; GPU 2 has ~17 GiB free VRAM
ALLP_FLOWS = (800, 1000, 1200, 1400, 1600)
ALLP_PENS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
ALLP_SEEDS = (42, 73)
ALLP_METHODS = ('FCFS-AIM', 'VP-DFST', 'PPO', 'MAPPO', 'SAC', 'DreamerV3-Actor', 'CGC-Statutory')
ACCELERATED = {'CWM-DAG', 'PPO', 'MAPPO', 'SAC', 'DreamerV3-Actor', 'A_NoOccWM'}

LATENCY_FLOWS_FULL = (800, 1200, 1600, 2000, 2400, 2800, 3000)
LATENCY_PLAN_BY_METHOD = {
    'Max-Pressure': LATENCY_FLOWS_FULL,
    'CWM-DAG': LATENCY_FLOWS_FULL,
    'CGC-Statutory': LATENCY_FLOWS_FULL,
    'SAC': LATENCY_FLOWS_FULL,
    'MAPPO': LATENCY_FLOWS_FULL,
    'PPO': LATENCY_FLOWS_FULL,
    'DreamerV3-Actor': LATENCY_FLOWS_FULL,
    'VTL-Phase': (800, 1200, 1600, 2000, 2400),
    'FCFS-AIM': (800, 1200, 1600, 2000, 2400),
    'VP-DFST': (800, 1200),
}


def wait_safe_memory():
    while stage11_resources.available_memory_kb() < SAFE_MIN_AVAILABLE_KB:
        time.sleep(5)


def verify_frozen():
    frozen = json.loads((EVIDENCE / 'frozen_before_eval.json').read_text())
    for rel, digest in frozen['files'].items():
        actual = sha(ROOT / rel)
        assert actual == digest, f'Frozen file changed: {rel}'
    return frozen


def worker_main(args):
    stage11_resources.protect_worker()
    stage11_resources.MIN_AVAILABLE_KB = SAFE_MIN_AVAILABLE_KB
    wait_safe_memory()
    verify_frozen()

    from scripts import stage12_m2_benchmark as b
    gpu = args.method in ACCELERATED
    b.environment(gpu)

    case = (int(args.case[0]), float(args.case[1]), int(args.case[2]))
    group = args.group

    # Allow m2_sota_allp cleanly without mutating frozen m2_plan.json
    orig_registered = b.registered_cases
    if group == 'm2_sota_allp':
        allp_cases = tuple((q, p, s) for q in ALLP_FLOWS for p in ALLP_PENS for s in ALLP_SEEDS)
        b.registered_cases = lambda g: allp_cases if g == 'm2_sota_allp' else orig_registered(g)

    learner = ranker = policy = None
    if args.method in ('PPO', 'MAPPO', 'SAC'):
        from src.baselines.rl_marl_baselines import Learner
        directory = EVIDENCE / 'rl_training' / args.method
        learner = Learner(args.method, seed=2101, diagnostic_dir=directory)
        learner.load(directory / 'checkpoint.pkl')
    if args.method in ('CWM-DAG', 'A_NoOccWM'):
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        frozen_s8 = json.loads((ROOT / 'stage8_evidence/frozen_before_eval.json').read_text())
        cp = Path(frozen_s8['checkpoint']['path'])
        ranker = LiveDreamerRanker(cp, ROOT, platform='cuda', expected_sha256=frozen_s8['checkpoint']['sha256'])
    if args.method == 'DreamerV3-Actor':
        from src.baselines.rl_marl_baselines import load_dreamer
        from src.wmrl.dreamer_traffic import TrafficPolicy
        policy = TrafficPolicy(load_dreamer(EVIDENCE / 'rl_training/DreamerV3-Actor'), zero=False, mode='eval')

    res = b.run(case, args.method, ranker=ranker, group=group, learner=learner, policy=policy,
                profile=(group == 'm2_latency'))
    if res is not None and group == 'm2_sota_allp':
        # Compute and cache metrics immediately into stage12_evidence/m2_metrics_allp/
        cache_allp_metric(case, args.method)


def cache_allp_metric(case, method):
    """Compute identical full-cohort metrics for an m2_sota_allp run and compress trajectory."""
    from scripts import stage12_m2_metrics as m2
    import xml.etree.ElementTree as ET

    d = OUT / 'm2_sota_allp' / case_name(case) / method / 'pair/controlled'
    complete = d.parent.parent / 'complete.json'
    if not complete.exists():
        return None
    cache = EVIDENCE / 'm2_metrics_allp' / case_name(case) / f'{method}.json'
    completion_hash = sha(complete)
    if cache.exists():
        rec = json.loads(cache.read_text())
        if rec.get('completion_sha256') == completion_hash:
            return rec

    rows = m2.read_rows(d / 'vehicle_summary.csv')
    base = m2.read_rows(OUT / 'scan' / case_name(case) / 'NonCoop-Rule/pair/controlled/vehicle_summary.csv')
    ref = {r['vehicle_id']: r for r in base}
    types = {r['vehicle_id']: r['vehicle_type'] for r in rows}
    route = m2.demand(case) / 'demand/traffic.rou.xml'
    expected = {v.get('id'): v.get('type') for v in ET.parse(route).getroot().findall('vehicle')}
    assert types == expected and set(ref) == set(expected)
    result = json.loads(complete.read_text())
    assert result['route_sha256'] == sha(route) and result['hdv_control_commands'] == 0
    groups = {}
    for kind in ('ICV', 'HDV', 'All'):
        sel = [r for r in rows if kind == 'All' or r['vehicle_type'] == kind]
        n = len(sel)
        g = dict(n=n, completed=sum(r['completed'] == 'True' for r in sel),
                 unspawned=sum(not r['depart'] for r in sel),
                 unfinished=sum(r['completed'] != 'True' for r in sel),
                 throughput_vph=6. * sum(60 <= float(r['arrival'] or -1) < 660 for r in sel))
        for metric in ('waiting_time', 'time_loss', 'duration'):
            vals = [float(r[metric] or 0) for r in sel]
            nat = [float(ref[r['vehicle_id']][metric] or 0) for r in sel]
            delta = [x - y for x, y in zip(vals, nat)]
            g.update({metric: sum(vals) / n if n else None, metric + '_sum': sum(vals),
                      metric + '_delta': sum(delta) / n if n else None,
                      metric + '_reduction_pct': -100 * sum(delta) / sum(nat) if sum(nat) else None})
            if kind == 'ICV' and metric != 'duration':
                g.update({metric + '_values': vals, metric + '_native_values': nat, metric + '_deltas': delta})
        groups[kind] = g
    collisions = list(ET.parse(d / 'collisions.xml').getroot().iter('collision'))
    icv = sum(any(types.get(c.get(k)) == 'ICV' for k in ('collider', 'victim')) for c in collisions)
    hdv = sum(all(types.get(c.get(k)) == 'HDV' for k in ('collider', 'victim')) for c in collisions)
    rec = dict(case=list(case), method=method, groups=groups, source=str(d),
               completion_sha256=completion_hash, controller_sha256=result['controller_sha256'],
               route_sha256=sha(route), vehicle_manifest_identity=True,
               collisions=len(collisions), icv_collisions=icv, hdv_hdv_collisions=hdv,
               unknown_collisions=len(collisions) - icv - hdv,
               teleports=sum(r['teleport'] == 'True' for r in rows),
               throughput_vph=groups['All']['throughput_vph'],
               completion_pct=100 * groups['All']['completed'] / groups['All']['n'],
               hdv_control_commands=result['hdv_control_commands'],
               terminated_early=result['terminated_early'])
    write(cache, rec)
    # Compress trajectory to save disk space
    traj_path = d / 'vehicle_trajectory.csv'
    if traj_path.exists():
        import gzip, shutil
        gz_path = traj_path.with_suffix('.csv.gz')
        with traj_path.open('rb') as src, gzip.open(gz_path, 'wb', compresslevel=1) as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        traj_path.unlink()
    return rec


def spawn_worker(case, method, group, gpu_dev=None):
    from scripts.stage11_native_ssm import launch_environment
    target = OUT / group / case_name(case) / method
    if (target / 'complete.json').exists():
        return 0
    if target.exists():
        backup = OUT / 'interrupted_evaluation' / group / case_name(case) / f'{method}_{time.time_ns()}'
        backup.parent.mkdir(parents=True, exist_ok=True)
        target.rename(backup)
    env = dict(os.environ, **launch_environment())
    env.update(
        CUDA_VISIBLE_DEVICES='' if gpu_dev is None else str(gpu_dev),
        XLA_PYTHON_CLIENT_PREALLOCATE='false',
        XLA_PYTHON_CLIENT_MEM_FRACTION='0.14',
        OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1',
    )
    log = EVIDENCE / 'logs' / f'finalize_{group}_{case_name(case)}_{method}_{time.time_ns()}.log'
    with log.open('w') as f:
        proc = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__).resolve()),
             '--worker', '--group', group, '--method', method, '--case', *map(str, case)],
            env=env, stdout=f, stderr=subprocess.STDOUT)
        return proc.wait()


def run_allp_supplement():
    print('=== PART 1: Signal-Outperformance All-Penetration (800-1600 veh/h) SOTA Supplement ===', flush=True)
    m2_plan = json.loads((EVIDENCE / 'm2_plan.json').read_text())
    existing_eval = {tuple(c) for c in m2_plan['evaluation']}
    missing_cases = [
        (q, p, s)
        for q in ALLP_FLOWS
        for p in ALLP_PENS
        for s in ALLP_SEEDS
        if (q, p, s) not in existing_eval
    ]
    jobs = [(c, m) for c in missing_cases for m in ALLP_METHODS
            if not (OUT / 'm2_sota_allp' / case_name(c) / m / 'complete.json').exists()]
    print(f'Missing low-p cases: {len(missing_cases)}, remaining jobs: {len(jobs)}', flush=True)
    if not jobs:
        return

    cpu_q, gpu_q = Queue(), Queue()
    for c, m in jobs:
        (gpu_q if m in ACCELERATED else cpu_q).put((c, m))

    failures = []
    done = [0]

    def consume(q, gpu_dev):
        while True:
            try:
                c, m = q.get_nowait()
            except Empty:
                return
            wait_safe_memory()
            t0 = time.time()
            code = spawn_worker(c, m, 'm2_sota_allp', gpu_dev)
            dt = time.time() - t0
            done[0] += 1
            if code != 0:
                failures.append((c, m, code))
            print(f'[ALLP {done[0]}/{len(jobs)}] {case_name(c)} {m:16s} rc={code} ({dt:.1f}s)', flush=True)

    # Low concurrency: 3 CPU workers + 2 GPU-2 workers (~4-5 GiB RAM total, >=40 GiB free)
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(consume, cpu_q, None) for _ in range(3)] + [
            pool.submit(consume, gpu_q, GPU_DEVICE) for _ in range(2)
        ]
        for f in futs:
            f.result()
    assert not failures, f'ALLP failures: {failures}'
    # Also ensure metrics cache exists for all completed m2_sota_allp runs
    for c in missing_cases:
        for m in ALLP_METHODS:
            cache_allp_metric(c, m)
    print('=== PART 1 COMPLETE ===', flush=True)


def run_isolated_latency():
    import numpy as np
    print('=== PART 2: Isolated Single-Process Warm-Run Latency ===', flush=True)
    results = {}
    for m in ('NonCoop-Rule', 'Signal-Control'):
        results[m] = {
            str(q): dict(n=0, not_applicable=True,
                         reason='Native embedded signal/vehicle logic is outside the external decision timer.')
            for q in LATENCY_FLOWS_FULL
        }

    for method, flows in LATENCY_PLAN_BY_METHOD.items():
        results[method] = {}
        for q in flows:
            case = (q, 1.0, 42)
            wait_safe_memory()
            gpu_dev = GPU_DEVICE if method in ACCELERATED else None
            t0 = time.time()
            code = spawn_worker(case, method, 'm2_latency', gpu_dev)
            assert code == 0, f'Latency failed: {method} {case} rc={code}'
            directory = OUT / 'm2_latency' / case_name(case) / method
            ticks = {}
            for row in json.loads((directory / 'latency.json').read_text()):
                ticks[row['t']] = ticks.get(row['t'], 0.) + row['ms']
            values = [v for t, v in sorted(ticks.items()) if t >= 60.]
            assert values
            entry = dict(
                case=list(case), n=len(values),
                mean_ms=float(np.mean(values)),
                p50_ms=float(np.quantile(values, 0.50)),
                p95_ms=float(np.quantile(values, 0.95)),
                p99_ms=float(np.quantile(values, 0.99)),
                max_all_ticks_ms=float(max(ticks.values())),
                exceed_200ms_pct=float(100.0 * sum(v > 200.0 for v in values) / len(values)),
                source_sha256=sha(directory / 'latency.json'),
                isolated=True,
            )
            results[method][str(q)] = entry
            print(f'[LATENCY] {method:16s} Q={q:4d} p50={entry["p50_ms"]:6.2f}ms p95={entry["p95_ms"]:6.2f}ms '
                  f'p99={entry["p99_ms"]:6.2f}ms >200ms={entry["exceed_200ms_pct"]:.2f}% ({time.time()-t0:.1f}s)',
                  flush=True)
            write(EVIDENCE / 'latency_progress.json', results)
        # Mark unmeasured gridlocked high-demand tiers explicitly for VTL-Phase / FCFS-AIM / VP-DFST
        for q in LATENCY_FLOWS_FULL:
            if str(q) not in results[method]:
                results[method][str(q)] = dict(
                    case=[q, 1.0, 42], n=0, gridlocked_omitted=True,
                    reason='Method suffered severe incomplete gridlock (>25-48 min wall-clock) at this peak demand; omitted from isolated latency curve.'
                )

    write(EVIDENCE / 'latency_s12.json', dict(
        results=results,
        warmup_seconds=60,
        roadside_budget_ms=200,
        case_plan=[[q, 1.0, 42] for q in LATENCY_FLOWS_FULL],
        scope='Observe, roadside and vehicle decisions, execute; synchronous model work included. Simulation stepping and serialization excluded.',
        scenario='Strictly single-process isolated warm runs (p=100%, seed=42), GPU 0 untouched.',
    ))
    print('=== PART 2 COMPLETE ===', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--group', default='m2_sota_allp')
    ap.add_argument('--method', default='')
    ap.add_argument('--case', nargs=3, type=float)
    ap.add_argument('--part', choices=('all', 'allp', 'latency'), default='all')
    args = ap.parse_args()
    if args.worker:
        worker_main(args)
        return
    stage11_resources.protect_worker()
    verify_frozen()
    if args.part in ('all', 'allp'):
        run_allp_supplement()
    if args.part in ('all', 'latency'):
        run_isolated_latency()


if __name__ == '__main__':
    main()
