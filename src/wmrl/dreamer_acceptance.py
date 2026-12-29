"""Readiness, exact coverage, and unchanged native acceptance for joint Dreamer.

This module never trains a model or changes historical acceptance thresholds.
The scalar native pass and evidence for incremental Actor/LLM benefit remain
separate: passing the native matrix alone is not the entire research objective.
"""
import hashlib
import itertools
import json
from pathlib import Path

from src.evaluation.paired_penetration import aggregate_paired_matrix
from src.wmrl.mastery_curriculum import STAGES, advance, assess_case, read_case


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


def jobs(protocol, split):
    if split not in ('development', 'blind'):
        raise ValueError('Unknown formal split')
    registered = dict(schema='dreamer_final_acceptance_v1', required_curriculum_stages=6,
        development_seeds=list(range(1061, 1073)), blind_seeds=list(range(2001, 2013)),
        flows=[800, 1000, 1200, 1400], penetrations=[.1, .2, .4, .6, .8, 1.],
        evaluation_modes=['sample', 'mean_stress'], expected_cases_per_mode_per_split=288)
    if any(protocol.get(k) != v for k,v in registered.items()):
        raise ValueError('Formal dimensions differ from the preregistered full matrix')
    seeds = protocol[split + '_seeds']
    development, blind = set(protocol['development_seeds']), set(protocol['blind_seeds'])
    train = set(range(1001, 1025)) | set(range(1049, 1061))
    if development & blind or train & (development | blind):
        raise ValueError('Formal/train seed pools overlap')
    for values in (seeds, protocol['flows'], protocol['penetrations']):
        if len(values) != len(set(values)) or not values:
            raise ValueError('Duplicate or empty formal dimension')
    result = [dict(flow=f, penetration=p, seed=s) for f, p, s in itertools.product(
        protocol['flows'], protocol['penetrations'], seeds)]
    if len(result) != protocol['expected_cases_per_mode_per_split']:
        raise ValueError('Formal matrix coverage differs from registered protocol')
    if protocol['evaluation_modes'] != ['sample', 'mean_stress']:
        raise ValueError('Both registered policy modes are required')
    return result


def key(case):
    return (int(case['flow']), float(case['penetration']), int(case['seed']))


def retention_locations(row, previous, specification):
    """Resolve original evidence using its source run's recorded cadence."""
    run=Path(row['cases'][0]['actor_directory']).parents[1]
    source=read(run/'protocol.json') if (run/'protocol.json').exists() else specification
    local=row['segment_training_episodes']
    clock=(row['training_episodes'] if source.get('cadence_contract')==
           'stage_evaluations_global_retention_v1' else local)
    variant=(clock//source['eval_interval'])%4
    seed=source['dev_seeds'][variant]
    if 'retention_cases' in row:
        records=[r for r in row['retention_cases'] if r['stage']==previous]
        if len(records)!=1 or records[0]['seed']!=seed or records[0]['variant']!=variant:
            raise ValueError('Retention provenance differs from the source cadence')
        return Path(records[0]['zero_directory']),Path(records[0]['actor_directory']),seed
    def completed(name):
        return Path(read(run/name/'done.json')['directory'])
    return (completed(f'dev_zero_l{previous}_v{variant}_s{seed}'),
            completed(f'retention_{local:03d}_l{previous}_v{variant}_s{seed}'),seed)


def curriculum_evidence(history, specification, *, case_reader=read_case):
    """Recompute the two qualifying rounds per stage from real case artifacts."""
    artifacts = set()
    expected_seeds = set(specification['dev_seeds'])
    for stage in range(len(STAGES)):
        rows = [r for r in history if r['stage'] == stage][-2:]
        if len(rows) != 2 or rows[0]['training_episodes'] >= rows[1]['training_episodes']:
            raise ValueError(f'Stage {stage} lacks two distinct qualifying rounds')
        recalculated = []
        for row in rows:
            if any(len(row[k]) != len(expected_seeds) or
                   {c['seed'] for c in row[k]} != expected_seeds
                   for k in ('cases', 'mean_stress_cases')):
                raise ValueError('Incomplete curriculum development cases')
            zeros = {c['seed']: c['zero_directory'] for c in row['cases']}
            checked = {}
            for mode, field in [('sample', 'cases'), ('mean_stress', 'mean_stress_cases')]:
                checked[mode] = []
                for case in row[field]:
                    zdir, adir = Path(zeros[case['seed']]), Path(case['actor_directory'])
                    meta = read(adir/'replay.json')
                    if (meta['behavior_checkpoint_sha256'] != row['checkpoint_sha256'] or
                            meta['mode'] != 'eval' or meta['evaluation_action'] != mode or
                            meta['seed'] != case['seed'] or meta['zero_residual']):
                        raise ValueError('Curriculum evidence used another checkpoint or policy mode')
                    result = assess_case(case_reader(zdir), case_reader(adir), stage)
                    checked[mode].append(result)
                    artifacts.update((zdir, adir))
            retained = []
            if {r['stage'] for r in row['retention']} != set(range(stage)):
                raise ValueError('Missing prior-stage retention evidence')
            for previous in range(stage):
                zdir,adir,seed=retention_locations(row,previous,specification)
                meta = read(adir/'replay.json')
                if (meta['behavior_checkpoint_sha256'] != row['checkpoint_sha256'] or
                        meta['mode'] != 'eval' or meta['evaluation_action'] != 'sample' or
                        meta['seed'] != seed or meta['zero_residual']):
                    raise ValueError('Retention evidence used another checkpoint or policy mode')
                retained.append(assess_case(case_reader(zdir), case_reader(adir), previous))
                artifacts.update((zdir, adir))
            actual = dict(row, passed=all(x['passed'] for values in checked.values() for x in values)
                and all(x['passed'] for x in retained))
            for mode, prefix in [('sample', ''), ('mean_stress', 'mean_stress_')]:
                for role in ('icv', 'all'):
                    values = [x[role + '_time_loss_vs_zero'] for x in checked[mode]]
                    actual[prefix + 'mean_' + role + '_gain_vs_zero'] = (
                        -sum(values) / len(values) if all(x is not None for x in values) else 0.)
            recalculated.append(actual)
        if advance(stage, rows[-1]['stage_episodes'], recalculated,
                   specification['minimum_stage_episodes'], specification['consecutive_passes']) != stage + 1:
            raise ValueError(f'Stage {stage} has not mastered its registered criteria')
    return sorted(artifacts)


def candidate_snapshot(root, run):
    root, run = Path(root), Path(run)
    spec, state = read(run/'protocol.json'), read(run/'status.json')
    if not (state['status'] == 'budget_complete' and state.get('curriculum_mastered')
            and state['stage'] == len(STAGES)):
        raise ValueError('All six difficulty stages must be mastered before a formal matrix')
    if (spec['curriculum'] != list(STAGES) or spec['minimum_stage_episodes'] != 24 or
            spec['consecutive_passes'] != 2 or spec['eval_interval'] != 12 or
            spec['evaluation_action'] != 'sample' or not spec['mean_stress_evaluation']):
        raise ValueError('Curriculum or policy-mode contract changed')
    checkpoint = Path(state['latest_checkpoint'])
    audit = read(checkpoint.parent/'update_audit.json')
    if digest(checkpoint) != audit['checkpoint_sha256'] or audit['after']['updates'] != state['joint_updates']:
        raise ValueError('Candidate checkpoint/counter mismatch')
    # The top-level run protocol can still contain the initial frozen-gate
    # setting. Always use the actual LAST LEARNER's configuration at stage 5.
    effective = read(checkpoint.parent/'protocol.json')
    if not effective['gate_enabled'] or effective['difficulty_stage'] != len(STAGES)-1:
        raise ValueError('Final candidate must retain the learned gate channel')
    history = read(run/'development_curve.json')
    if not history or history[-1]['checkpoint_sha256'] != audit['checkpoint_sha256']:
        raise ValueError('Latest candidate is not the checkpoint that completed qualification')
    files = {str(root/p): h for p, h in
        {**spec['code_sha256'], **spec['historical_weights_sha256']}.items()}
    for name in ('protocol.json', 'status.json', 'development_curve.json',
                 'training_progress.json', 'environment.json', 'pip_freeze.txt'):
        path = run/name; files[str(path)] = digest(path)
    for name in ('checkpoint.pkl', 'update_audit.json', 'effective_agent.yaml', 'protocol.json'):
        path = checkpoint.parent/name; files[str(path)] = digest(path)
    for directory in curriculum_evidence(history, spec):
        for name in ('comparison.json', 'replay.json', 'pair/controlled/episode_summary.json',
                     'pair/paired_vehicle_deltas.csv'):
            path = directory/name; files[str(path)] = digest(path)
    snapshot = dict(candidate_run=str(run), checkpoint=str(checkpoint),
        checkpoint_sha256=audit['checkpoint_sha256'], updates=state['joint_updates'],
        effective_training_protocol=effective, files=files,
        formal_protocol=read(root/'configs/wmrl/dreamer_final_acceptance_protocol.json'))
    verify_files(snapshot)
    snapshot['fingerprint'] = fingerprint(snapshot)
    return snapshot


def verify_files(snapshot):
    if 'fingerprint' in snapshot and fingerprint({k:v for k,v in snapshot.items() if k!='fingerprint'}) != snapshot['fingerprint']:
        raise ValueError('Candidate manifest fingerprint changed')
    for path, expected in snapshot['files'].items():
        if digest(path) != expected:
            raise ValueError('Frozen candidate/evidence changed: ' + path)


def claim_blind(ledger, output, candidate_fingerprint):
    """One frozen blind evaluation; resuming that exact run is allowed."""
    record = dict(output=str(Path(output).resolve()), candidate_fingerprint=candidate_fingerprint)
    path = Path(ledger)
    if path.exists():
        if read(path) != record:
            raise ValueError('Blind pool already reserved for another frozen evaluation')
        return
    with path.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.flush()
        import os
        os.fsync(stream.fileno())


def validate_development(report, candidate_fingerprint):
    if (report.get('split') != 'development' or
            report.get('candidate_fingerprint') != candidate_fingerprint or
            not report.get('coverage_complete') or not report.get('formal_acceptance_passed')):
        raise ValueError('Complete passing development matrix for this exact candidate is required')


def summarize(protocol, split, records, candidate_fingerprint):
    expected = {key(x) for x in jobs(protocol, split)}
    keys = [key(x) for x in records]
    if len(keys) != len(set(keys)) or any(x not in expected for x in keys):
        raise ValueError('Duplicated or out-of-scope matrix case')
    for record in records:
        if not record.get('completed'):
            continue
        if set(record['actors']) != set(protocol['evaluation_modes']):
            raise ValueError('Completed matrix case is missing a policy mode')
        for result in [record['zero'], *record['actors'].values()]:
            contract = result['comparison']['pair_contract']
            actual = (contract['target_vehicles_per_hour'], contract['target_icv_penetration'], contract['seed'])
            if actual != key(record):
                raise ValueError('Recorded matrix case disagrees with actual pair contract')
    complete = set(keys) == expected and all(x.get('completed') for x in records)
    summary = dict(split=split, candidate_fingerprint=candidate_fingerprint,
        expected_cases_per_mode=len(expected), recorded_cases=len(records), coverage_complete=complete,
        failures=[x for x in records if not x.get('completed')], modes={},
        formal_acceptance_passed=False, llm_incremental_benefit_demonstrated=False,
        full_research_goal_complete=False)
    for mode in protocol['evaluation_modes']:
        selected = [r for r in records if r.get('completed')]
        comparisons = [r['actors'][mode]['comparison'] for r in selected]
        aggregates = dict(full=aggregate_paired_matrix(comparisons))
        for flow in protocol['flows']:
            aggregates[str(flow)] = aggregate_paired_matrix([
                r['actors'][mode]['comparison'] for r in selected if r['flow'] == flow])
        deltas = [r['actors'][mode]['versus_zero'] for r in selected]
        mode_complete = complete and all(r['actors'][mode]['complete_pair'] for r in selected)
        summary['modes'][mode] = dict(coverage_complete=mode_complete, native_aggregates=aggregates,
            formal_acceptance_passed=mode_complete and all(x['formal_acceptance_passed'] for x in aggregates.values()),
            zero_comparator=dict(cases=deltas,
                mean_icv_time_loss_change=None if not deltas else sum(x['icv_time_loss_change'] for x in deltas)/len(deltas),
                mean_fleet_time_loss_change=None if not deltas else sum(x['fleet_time_loss_change'] for x in deltas)/len(deltas),
                note='Incremental Actor evidence; native pass alone does not demonstrate Actor or LLM benefit'))
    summary['formal_acceptance_passed'] = complete and all(
        x['formal_acceptance_passed'] for x in summary['modes'].values())
    return summary
