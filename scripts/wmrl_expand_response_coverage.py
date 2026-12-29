#!/usr/bin/env python3
"""Collect four predeclared training clocks and verify every full continuation.

No model is trained here. Existing training and development pools remain frozen;
new outcomes never select cases or clocks. Failed restart evidence is preserved.
"""
from pathlib import Path
import argparse, gc, hashlib, json, os, shutil, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.wmrl_atomic_json import write
from src.wmrl import fork_credit as F

CLOCKS = (110., 230., 430., 550.)
PROFILES = ((1000, 40), (1400, 60))


def complete_case_ids(records, cases):
    """Refuse the legacy card loader's silent unequal-population exclusion."""
    expected = []
    for source, record in records:
        digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        for branch in record['branches']:
            if branch['option'] == 'teacher':
                continue
            expected.append(hashlib.sha256(
                f'{digest}/{record["fork_time"]}/{branch["name"]}'.encode()).hexdigest()[:20])
    actual = [case['card']['case_id'] for case in cases]
    if not expected or len(set(expected)) != len(expected) or len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError('Every original branch must remain; missing or duplicate cards')
    return sorted(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.workers < 1:
        raise ValueError('Positive worker count required')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < 50*1024**3:
        raise RuntimeError('Requires at least 50 GiB free storage')
    args.output.mkdir()
    source_paths = [p for folder in ('src', 'scripts', 'configs') for p in (ROOT/folder).rglob('*')
                    if p.suffix in ('.py', '.yaml', '.yml') and '__pycache__' not in p.parts]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    state = dict(status='predeclared', clocks=list(CLOCKS), profiles=[list(p) for p in PROFILES],
        training_seeds=sorted(F.TRAIN), expected_jobs=len(CLOCKS)*len(PROFILES)*len(F.TRAIN),
        hold_s=2.4, horizon_s=8.4, workers=args.workers,
        source_root=str(ROOT), source_sha256=hashes,
        selection='All eight options at every eligible selected vehicle at four fixed clocks; no outcome filtering',
        empty_opportunities_retained=True, existing_pools_modified=False,
        development_used=False, blind_data_used=False, model_trained=False,
        formal_acceptance_evaluated=False, stages=[])
    state_path = args.output/'pipeline_state.json'
    write(state_path, state)
    def check_source():
        if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest for name,digest in hashes.items()):
            raise ValueError('Frozen source changed during collection')
    def run(name, script, parameters):
        check_source()
        if shutil.disk_usage(args.output).free < 50*1024**3:
            raise RuntimeError('Storage below the preserved 50 GiB floor')
        command = [sys.executable, str(ROOT/'scripts'/script), *map(str, parameters)]
        stage = dict(name=name, command=command, status='running')
        state['stages'].append(stage); state.update(status='running', active_stage=name)
        write(state_path, state)
        print(json.dumps(dict(event='started', stage=name)), flush=True)
        with (args.output/(name+'.log')).open('x') as log:
            result = subprocess.run(command, cwd=ROOT, env=dict(os.environ,
                OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES=''),
                stdout=log, stderr=subprocess.STDOUT)
        stage.update(returncode=result.returncode, status='complete' if result.returncode == 0 else 'failed')
        write(state_path, state)
        if result.returncode:
            raise RuntimeError(name+' failed; preserve all outputs')
        check_source()
        print(json.dumps(dict(event='complete', stage=name)), flush=True)
    def all_cases_retained(path, expected):
        rows = json.loads((path/'completion_summary.json').read_text())
        if len(rows) != len(expected) or {r['case_id'] for r in rows} != set(expected):
            raise ValueError('Completion population changed')
        return rows
    try:
        raw = args.output/'raw'; proposal = args.output/'all_cases_proposal.json'
        run('collect', 'wmrl_collect_action_responses.py', [
            '--teacher', args.teacher, '--output', raw, '--times', *CLOCKS,
            '--training-only', '--hold', 2.4, '--workers', args.workers])
        summary = json.loads((raw/'summary.json').read_text())
        protocol = json.loads((raw/'protocol.json').read_text())
        if summary['submitted'] != state['expected_jobs'] or summary['completed'] != state['expected_jobs'] or summary['failures']:
            raise ValueError('Scheduled job population changed')
        if protocol['development_seeds'] or not protocol['training_only'] or set(protocol['training_seeds']) != F.TRAIN:
            raise ValueError('Training split changed')
        done = list((raw/'train').rglob('done.json')); empty = list((raw/'train').rglob('no_candidate.json'))
        if len(done)+len(empty) != state['expected_jobs']:
            raise ValueError('An opportunity vanished from the manifest')
        cases = F.cases([raw/'train'], F.TRAIN, .4)
        records = [(p, json.loads(line)) for p in sorted((raw/'train').rglob('forks.jsonl'))
                   for line in p.read_text().splitlines() if line.strip()]
        expected = complete_case_ids(records, cases)
        write(proposal, dict(fork_sources=[str(raw/'train')], action_interval_s=.4,
            training_cards=[c['card'] for c in cases], all_outcomes_retained=True,
            source_protocol_sha256=hashlib.sha256((raw/'protocol.json').read_bytes()).hexdigest(),
            selection=state['selection'], formal_acceptance_evaluated=False))
        state.update(cases=len(cases), independent_origins=len(records), empty_opportunities=len(empty),
            proposal_sha256=hashlib.sha256(proposal.read_bytes()).hexdigest())
        write(state_path, state)
        # Each raw fork contains full branch arrays. The next subprocess loads
        # its own cards; do not retain an unnecessary second complete copy here.
        del cases, records
        gc.collect()
        full = args.output/'full_completion'; audited = args.output/'full_audited'
        run('full_completion', 'wmrl_verify_fork_completion.py', [
            '--proposal', proposal, '--output', full, '--workers', args.workers,
            '--state-precision', 17, '--retain-policy-replay'])
        all_cases_retained(full, expected)
        run('full_array_audit', 'wmrl_validate_completion_trajectories.py', [
            '--completion', full, '--proposal', proposal, '--output', audited])
        checked = audited
        if not all(r['accepted'] for r in all_cases_retained(audited, expected)):
            repaired = args.output/'origin_repaired'; checked = args.output/'repaired_audited'
            run('origin_repair', 'wmrl_repair_fork_from_origin.py', [
                '--completion', audited, '--proposal', proposal, '--output', repaired, '--workers', args.workers])
            run('repaired_array_audit', 'wmrl_validate_completion_trajectories.py', [
                '--completion', repaired, '--proposal', proposal, '--output', checked])
        rows = all_cases_retained(checked, expected)
        if not all(r['accepted'] and r['all_vehicles_accounted'] for r in rows):
            raise ValueError('Complete continuation verification still fails')
        verified = args.output/'verified_responses'; replay = args.output/'complete_replay'
        windows = args.output/'intervention_windows'
        run('merge', 'wmrl_merge_verified_responses.py', ['--responses', raw, '--completion', checked, '--output', verified])
        run('build_replay', 'wmrl_build_intervention_replay.py', ['--completion', checked, '--proposal', proposal, '--output', replay])
        run('prepare_windows', 'wmrl_prepare_intervention_windows.py', [
            '--replays', replay, '--expected-cases', len(expected), '--output', windows])
        check_source()
        state.update(status='complete', verified_responses=str(verified), intervention_windows=str(windows),
            checked_completion=str(checked), all_original_cases_retained=True, joint_qualified=False)
        write(state_path, state)
    except Exception as error:
        state.update(status='failed', error=repr(error)); write(state_path, state); raise


if __name__ == '__main__':
    main()
