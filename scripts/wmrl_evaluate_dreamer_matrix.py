#!/usr/bin/env python3
"""Frozen joint-Dreamer Actor through the original SUMO paired matrix.

Each scene runs zero CGC, sampled Actor, and mean-stress Actor in independent
processes via the SAME collection adapter as actual learning. No training call,
reward gate, old Actor loader, shortened episode, or modified acceptance gate.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.wmrl.dreamer_acceptance import (candidate_snapshot, claim_blind, digest,
    fingerprint, jobs, key, read, summarize, validate_development, verify_files)
from src.wmrl.mastery_curriculum import read_case, validate_movements
from wmrl_continue_dreamer_joint import write


class PauseEvaluation(RuntimeError):
    """Resource/integrity interruption; do not convert unrun cases into outcomes."""


def evidence(directory):
    names = ('protocol.json', 'replay.npz', 'replay.json', 'comparison.json',
        'pair/controlled/episode_summary.json', 'pair/paired_vehicle_deltas.csv',
        'pair/native_baseline_config.yaml', 'pair/controlled_config.yaml',
        'pair/controlled/tripinfo.xml')
    return {str(directory/name): digest(directory/name) for name in names}


def check_records(records):
    for record in records:
        for path, expected in record.get('evidence', {}).items():
            if digest(path) != expected:
                raise ValueError('Completed evaluation artifact changed: ' + path)


def development_readiness(path, candidate):
    directory = Path(path).parent
    registered = read(directory/'manifest.json')
    if registered['split'] != 'development' or registered['candidate']['fingerprint'] != candidate['fingerprint']:
        raise ValueError('Development provenance belongs to a different candidate/split')
    records = read(directory/'records.json')
    check_records(records)
    actual = summarize(candidate['formal_protocol'], 'development', records, candidate['fingerprint'])
    if fingerprint(actual) != fingerprint(read(path)):
        raise ValueError('Development report does not match its raw completed evidence')
    validate_development(actual, candidate['fingerprint'])
    return {str(p): digest(p) for p in (Path(path), directory/'records.json', directory/'manifest.json')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate-run', type=Path, required=True)
    p.add_argument('--split', choices=['development', 'blind'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--development-report', type=Path)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    out = a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs') or out == ROOT/'outputs':
        raise ValueError('Formal output must be a dedicated project outputs directory')
    if a.workers not in (1, 2):
        raise ValueError('Use one or two isolated evaluators on the explicitly selected GPU')
    candidate = candidate_snapshot(ROOT, a.candidate_run.resolve())
    protocol = candidate['formal_protocol']
    planned = jobs(protocol, a.split)
    import yaml
    historical = yaml.safe_load((ROOT/'configs/historical_v348.yaml').read_text())['episode']
    movements = validate_movements(historical['movement_probabilities'])
    if not all(x > 0 for x in movements.values()):
        raise ValueError('Formal evaluation requires all twelve historical movements')
    actual_pip = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    parent_pip = (Path(candidate['candidate_run'])/'pip_freeze.txt').read_text()
    parent_env = read(Path(candidate['candidate_run'])/'environment.json')
    if actual_pip != parent_pip or sys.version != parent_env['version']:
        raise ValueError('Candidate software environment changed')
    if a.gpu != parent_env['gpu']:
        raise ValueError('Use the candidate training GPU for the registered formal evaluation')
    development_files = {}
    if a.split == 'blind':
        if a.development_report is None:
            raise ValueError('Blind evaluation requires a passing development report')
        development_files = development_readiness(a.development_report.resolve(), candidate)
    elif a.development_report is not None:
        raise ValueError('Development report is only a prerequisite for blind evaluation')
    # Readiness is derived from recomputed evidence, never from flipping the
    # preregistration's historical "currently authorized" status flag.
    manifest = dict(schema='dreamer_formal_matrix_v1', split=a.split, candidate=candidate,
        planned_cases=planned, movements=movements, workers=a.workers, gpu=a.gpu,
        development_files=development_files, adapter_sha256=digest(__file__),
        contract_module_sha256=digest(ROOT/'src/wmrl/dreamer_acceptance.py'),
        formal_gates_implementation='src.evaluation.paired_penetration.aggregate_paired_matrix',
        original_acceptance_modified=False)
    if out.exists() and not a.resume:
        raise FileExistsError(out)
    if a.resume and (not out.is_dir() or read(out/'manifest.json') != manifest):
        raise ValueError('Resume must keep the exact candidate, split, environment and protocol')
    out.mkdir(exist_ok=a.resume)
    lock = (out/'runner.lock').open('w');fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not a.resume:
        write(out/'manifest.json', manifest)
    if a.split == 'blind':
        claim_blind(ROOT/'outputs/dreamer_blind_evaluation_registry.json', out, candidate['fingerprint'])
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(a.gpu), JAX_PLATFORMS='cuda',
        XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        JAX_COMPILATION_CACHE_DIR=str(Path.home()/'.cache/traffic_dreamer_joint'))

    def verify():
        try:
            verify_files(candidate)
        except (ValueError, OSError) as exc:
            raise PauseEvaluation(str(exc)) from exc
        if digest(__file__) != manifest['adapter_sha256'] or digest(ROOT/'src/wmrl/dreamer_acceptance.py') != manifest['contract_module_sha256']:
            raise PauseEvaluation('Formal adapter changed during evaluation')
        for path, expected in development_files.items():
            if digest(path) != expected:
                raise PauseEvaluation('Development qualification changed during blind evaluation')

    def phase(directory, job, mode, zero):
        verify()
        if shutil.disk_usage(out).free < 3*1024**3:
            raise PauseEvaluation('Less than 3 GiB available; preserve incomplete matrix')
        directory.mkdir(parents=True, exist_ok=True)
        if (directory/'failed.json').exists():
            raise RuntimeError('Recorded terminal worker failure: ' + str(directory))
        if (directory/'done.json').exists():
            done = read(directory/'done.json')
            for path, h in done['evidence'].items():
                if digest(path) != h:raise PauseEvaluation('Completed case changed')
            return Path(done['directory']), done['evidence']
        previous = sorted(directory.glob('attempt_*'))
        for old in previous:
            process = read(old/'process.json') if (old/'process.json').exists() else {}
            pid = process.get('pid')
            if pid and Path('/proc', str(pid)).exists():
                actual_command = Path('/proc', str(pid), 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
                if actual_command == process['command']:
                    raise PauseEvaluation('Prior case worker is still running; do not overlap it')
        attempt = directory/f'attempt_{len(previous):03d}';attempt.mkdir()
        config = dict(candidate['effective_training_protocol'],
            flow=job['flow'], penetration=job['penetration'], movement_probabilities=movements,
            evaluation_action=mode, formal_split=a.split, formal_candidate=candidate['fingerprint'],
            formal_only=True, replay_admissible_for_training=False)
        write(attempt/'protocol.json', config)
        cmd = [sys.executable, '-u', str(ROOT/'scripts/wmrl_train_dreamer_joint.py'),
            '--worker', 'collect', '--output', str(attempt), '--protocol', str(attempt/'protocol.json'),
            '--checkpoint', candidate['checkpoint'], '--seed', str(job['seed']), '--mode', 'eval']
        if zero:cmd.append('--zero')
        write(attempt/'command.json', cmd)
        with (attempt/'stdout.log').open('w') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            write(attempt/'process.json', dict(pid=proc.pid, command=cmd))
            code = proc.wait()
        if code:
            write(directory/'failed.json', dict(directory=str(attempt), returncode=code))
            raise RuntimeError(f'Formal worker failed {code}: {attempt}')
        verify()
        meta = read(attempt/'replay.json')
        if (meta['mode'] != 'eval' or meta['seed'] != job['seed'] or
                meta['behavior_checkpoint_sha256'] != candidate['checkpoint_sha256'] or
                meta['zero_residual'] != zero or meta['evaluation_action'] != mode):
            raise ValueError('Formal worker execution contract mismatch')
        hashes = evidence(attempt)
        write(directory/'done.json', dict(directory=str(attempt), evidence=hashes,
            interrupted_attempts=[str(x) for x in previous]))
        return attempt, hashes

    stop = threading.Event()

    def evaluate(job):
        if stop.is_set():raise PauseEvaluation('Dispatch stopped; case not started')
        base = out/f"flow{job['flow']:04d}"/f"p{round(job['penetration']*100):03d}"/f"s{job['seed']}"
        if (base/'result.json').exists():
            result = read(base/'result.json');check_records([result]);return result
        record = dict(job, completed=False, actors={}, evidence={})
        try:
            zd, hashes = phase(base/'zero', job, 'sample', True)
            record['evidence'].update(hashes)
            zero = read_case(zd);record['zero'] = dict(directory=str(zd), case=zero,
                comparison=read(zd/'comparison.json'))
            for mode in protocol['evaluation_modes']:
                ad, hashes = phase(base/mode, job, mode, False)
                record['evidence'].update(hashes)
                actor = read_case(ad)
                if actor['route_sha256'] != zero['route_sha256'] or actor['native'] != zero['native']:
                    raise ValueError('Actor and zero did not see identical native demand')
                complete_pair = all(x['all_arrived'] and not x['pending'] and not x['early_stop']
                    and not x['hdv_commands'] and not x['collisions'] and not x['teleports']
                    for x in (zero, actor))
                delta = dict(flow=job['flow'], penetration=job['penetration'], seed=job['seed'],
                    icv_time_loss_change=actor['icv']['time_loss_delta']-zero['icv']['time_loss_delta'],
                    fleet_time_loss_change=actor['all']['time_loss_delta']-zero['all']['time_loss_delta'],
                    hdv_time_loss_change=None if actor['hdv']['count']==0 else
                        actor['hdv']['time_loss_delta']-zero['hdv']['time_loss_delta'])
                record['actors'][mode] = dict(directory=str(ad), case=actor,
                    comparison=read(ad/'comparison.json'), complete_pair=complete_pair, versus_zero=delta)
            record['completed'] = True
        except PauseEvaluation:
            stop.set()
            raise
        except Exception as exc:
            record['error'] = repr(exc)
        base.mkdir(parents=True, exist_ok=True)
        write(base/'result.json', record)
        return record

    results = []
    pool = ThreadPoolExecutor(max_workers=a.workers)
    futures = []
    try:
        futures = [pool.submit(evaluate, j) for j in planned]
        for future in as_completed(futures):
            record = future.result();results.append(record)
            write(out/'status.json', dict(status='running', pid=os.getpid(),
                recorded=len(results), expected=len(planned),
                failures=sum(not x['completed'] for x in results), split=a.split))
            print('CASE', key(record), 'completed', record['completed'], flush=True)
        pool.shutdown(wait=True)
        verify();check_records(results)
        results.sort(key=key)
        write(out/'records.json', results)
        report = summarize(protocol, a.split, results, candidate['fingerprint'])
        write(out/'paired_matrix_report.json', report)
        write(out/'status.json', dict(status='complete', pid=os.getpid(), split=a.split,
            coverage_complete=report['coverage_complete'],
            formal_acceptance_passed=report['formal_acceptance_passed'], full_research_goal_complete=False))
    except BaseException as exc:
        stop.set()
        for future in futures:future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        write(out/'status.json', dict(status='execution_error', pid=os.getpid(), error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
