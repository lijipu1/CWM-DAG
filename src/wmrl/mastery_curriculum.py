"""Traffic capability curriculum, separate from unchanged formal acceptance.

Stage advancement measures real closed-loop behavior. Prediction diagnostics
never prohibit joint WM/actor/value updates. Language suggestions can select a
bounded training variant but cannot change thresholds, rewards or actuators.
"""
from __future__ import annotations
import csv
import json
from decimal import Decimal
from pathlib import Path
import numpy as np
from src.evaluation.individual_regression import paired_icv_regressions
from src.wmrl.obs import MOVES

STAGES = (
    dict(name='free_flow',flow=200,penetration=1.,gate_enabled=False,skill='keep isolated ICV rolling without added stops'),
    dict(name='same_approach',flow=400,penetration=1.,gate_enabled=False,skill='follow and turn in a cooperative platoon'),
    dict(name='crossing_cooperative',flow=600,penetration=1.,gate_enabled=False,skill='coordinate two crossing cooperative approaches'),
    dict(name='mixed_moderate',flow=800,penetration=.8,gate_enabled=False,skill='yield and coordinate around native HDV traffic'),
    dict(name='mixed_dense',flow=1200,penetration=.4,gate_enabled=False,skill='manage cross-movement queues without exporting delay'),
    dict(name='mixed_peak',flow=1400,penetration=.2,gate_enabled=True,skill='dense mixed traffic and learned hand-back'),
)


def validate_movements(values):
    if set(values) != set(MOVES): raise ValueError('Exactly the twelve physical movements are required')
    numbers=np.array([values[m] for m in MOVES],dtype=float)
    if not np.isfinite(numbers).all() or np.any(numbers<0) or not np.isclose(numbers.sum(),1,atol=1e-8):
        raise ValueError('Movement probabilities must be finite, nonnegative and sum to one')
    return {m:float(values[m]) for m in MOVES}


def domain(stage, variant):
    if not 0 <= stage < len(STAGES) or not 0 <= variant < 4: raise ValueError('Invalid stage/variant')
    approach='NSEW'[variant]
    if stage==0: active=[approach+'_S']
    elif stage==1: active=[approach+'_'+t for t in 'LSR']
    elif stage==2:
        pairs=(('N','E'),('S','W'),('E','S'),('W','N'))
        active=[a+'_'+t for a in pairs[variant] for t in 'LSR']
    else: active=list(MOVES)
    probabilities={m:(1/len(active) if m in active else 0.) for m in MOVES}
    # Mixed-stage variants keep all movements; the scheduler's explicit seed
    # families make their arrival randomness differ. No controller setting varies.
    return {**STAGES[stage], 'difficulty_stage':stage,'scenario_variant':variant,
            'movement_probabilities':validate_movements(probabilities)}


def replay_weights(stages, current, *, execution_signatures=None):
    """Allocate current-stage and rehearsal mass, optionally stratifying current-stage dynamics."""
    stages=np.asarray(stages)
    if np.any(stages>current) or np.any(stages<0): raise ValueError('Replay cannot contain future difficulty')
    now=stages==current;old=~now
    if not now.any(): raise ValueError('Current-stage experience required')
    result=np.empty(len(stages),float)
    current_mass=0.8 if old.any() else 1.0
    result[now]=current_mass/now.sum()
    if old.any():result[old]=.2/old.sum()
    if execution_signatures is not None:
        if len(execution_signatures)!=len(stages) or not now[-1]:
            raise ValueError('Expected one execution signature per episode, ending at the current stage')
        matching=np.array([s==execution_signatures[-1] for s in execution_signatures],dtype=bool)
        current_physics=now & matching
        previous_physics=now & ~matching
        if previous_physics.any():
            result[current_physics]=0.75*current_mass/current_physics.sum()
            result[previous_physics]=0.25*current_mass/previous_physics.sum()
    return result.tolist()


def _trip_delta_total(rows, field, delta_field):
    total = Decimal(0)
    for row in rows:
        controlled = row.get('controlled_' + field)
        native = row.get('native_' + field)
        if controlled in (None, '') or native in (None, ''):
            total += Decimal(row[delta_field])
        else:
            total += Decimal(controlled) - Decimal(native)
    return total


def _mean_change(actor, zero, key):
    if actor[key] is None or zero[key] is None:
        return None
    if 'trip_delta_totals' in actor and 'trip_delta_totals' in zero:
        # Subtract the measured totals before rounding either mean to a float.
        actor_count, baseline_count = actor['count'], zero['count']
        actor_total = Decimal(actor['trip_delta_totals'][key])
        baseline_total = Decimal(zero['trip_delta_totals'][key])
        difference = baseline_count * actor_total - actor_count * baseline_total
        return float(difference / (actor_count * baseline_count))
    return actor[key] - zero[key]


def read_case(directory):
    directory=Path(directory)
    comparison=json.loads((directory/'comparison.json').read_text())
    episode=json.loads((directory/'pair/controlled/episode_summary.json').read_text())
    with (directory/'pair/paired_vehicle_deltas.csv').open() as f:rows=list(csv.DictReader(f))
    def group(kind):
        values=rows if kind=='all' else [r for r in rows if r['vehicle_type']==kind]
        n = len(values)
        loss = _trip_delta_total(values, 'time_loss', 'time_loss_delta')
        wait = _trip_delta_total(values, 'waiting_time', 'waiting_time_delta')
        return dict(count=n,
            time_loss_delta=float(loss/n) if n else None, wait_delta=float(wait/n) if n else None,
            trip_delta_totals={'time_loss_delta':str(loss), 'wait_delta':str(wait)},
            tail_count=sum(float(r['waiting_time_delta'])>2 or float(r['time_loss_delta'])>6.5 for r in values))
    icv = group('ICV')
    # tail_count is the historical raw matrix screen (2 s waiting or 6.5 s time loss).
    # The paired evaluator separately checks both individual increments at 2 s.
    failures = paired_icv_regressions(rows, comparison)
    icv.update(matrix_tail_count=icv['tail_count'], paired_tail_count=len(failures))
    return dict(icv=icv,hdv=group('HDV'),all=group('all'),paired_icv_regressions=failures,
        route_sha256=comparison['route_identity']['route_sha256'],
        native={r['vehicle_id']:[r['vehicle_type'],r['native_waiting_time'],r['native_time_loss']] for r in rows},
        all_arrived=episode['all_arrived'],arrived=episode['arrived_count'],departed=episode['departed_count'],
        pending=episode['pending_depart_count'],early_stop=episode['training_terminated_early'],
        failure=episode.get('supervision_failure'),hdv_commands=episode['hdv_control_command_count'],
        collisions=comparison['controlled']['collision_count'],teleports=comparison['controlled']['teleport_count'],
        eligible=comparison['eligible_for_aggregate'],
        original_gates=comparison['supervision_gates'],
        original_no_regression_passed=comparison['no_regression_passed'])


def assess_case(zero, actor, stage):
    common=zero['native'].keys() & actor['native'].keys()
    if (zero['route_sha256']!=actor['route_sha256'] or
        any(zero['native'][k]!=actor['native'][k] for k in common)):
        raise ValueError('Learning capability requires identical paired demand and native outcomes')
    diff=lambda role,key: _mean_change(actor[role],zero[role],key)
    dt=diff('icv','time_loss_delta');dw=diff('icv','wait_delta');dh=diff('hdv','time_loss_delta');da=diff('all','time_loss_delta')
    # Old snapshots use tail_count for the raw matrix screen. Paired limits are in original_gates.
    actor_matrix_tails=actor['icv'].get('matrix_tail_count',actor['icv']['tail_count'])
    zero_matrix_tails=zero['icv'].get('matrix_tail_count',zero['icv']['tail_count'])
    # Keep every original safety/fairness/completion gate. The additional
    # condition is a learning-stage comparator, never deployment promotion.
    protected=bool(actor['eligible'] and actor['all_arrived'] and not actor['pending']
        and zero['native'].keys()==actor['native'].keys()
        and not actor['early_stop'] and actor['collisions']==0 and actor['teleports']==0
        and actor['hdv_commands']==0 and all(actor['original_gates'].values())
        and actor_matrix_tails<=zero_matrix_tails
        and (dh is None or dh<=0))
    passed=bool(protected and dt is not None and dw is not None and dt<=.05 and dw<=.05 and da is not None and da<=.05)
    return dict(passed=passed,protected=protected,stage=stage,icv_time_loss_vs_zero=dt,icv_wait_vs_zero=dw,
        hdv_time_loss_vs_zero=dh,all_time_loss_vs_zero=da,
        original_failed_gates=[k for k,v in actor['original_gates'].items() if not v],
        formal_promotion=False)


LEGACY_COMPARISON = 'residual_gain_v1'
NATIVE_COMPARISONS = ('native_cgc_mean_v1', 'native_cgc_each_v1', 'native_cgc_zero_margin_v1')


def native_cgc_round(row, comparison):
    """Grade both actor modes against paired native SUMO and neutral CGC on the same four demands."""
    if comparison not in NATIVE_COMPARISONS:
        raise ValueError('Unknown native and CGC course comparison')
    stage = row['stage']
    per_direction = comparison == 'native_cgc_each_v1'
    margin = 0. if comparison == 'native_cgc_zero_margin_v1' else .05
    cohort = row.get('cases', [])
    zero = {(c['variant'], c['seed']):c.get('zero') for c in cohort}
    directions = {v for v,_ in zero}
    retention = row.get('retention', [])
    retained = (sorted(r['stage'] for r in retention)==list(range(stage)) and all(r['passed'] for r in retention))
    result = dict(comparison=comparison, cgc_margin_s=margin, retention_passed=retained, modes={}, passed=False)
    if (len(cohort)!=4 or directions!=set(range(4)) or len({s for _,s in zero})!=4
            or any(z is None for z in zero.values())):
        result['missing']='four paired CGC development directions'
        return result
    for mode,key in (('sample','cases'),('mean_stress','mean_stress_cases')):
        cases = row.get(key, [])
        if len(cases)!=4 or {(c['variant'],c['seed']) for c in cases}!=set(zero) or any(not c.get('actor') for c in cases):
            result['missing']=mode
            return result
        states=[]
        for c in cases:
            actor, ref = c['actor'], zero[c['variant'],c['seed']]
            if any(p[role]['time_loss_delta'] is None for p in (actor,ref) for role in ('icv','all')):
                result['missing']=mode+' measured ICV or fleet time loss'
                return result
            assessment = assess_case(ref,actor,stage)
            protected = (assessment['protected'] and bool(actor['original_gates'])
                         and all(p['all_arrived'] and p['arrived']==p['departed'] and not any(
                             p[k] for k in ('early_stop','pending','collisions','teleports','hdv_commands')) for p in (actor,ref))
                         and actor['departed']==ref['departed'] and ref['eligible'])
            states.append(dict(seed=c['seed'],variant=c['variant'],protected=bool(protected),
                native_icv_saved_s=-actor['icv']['time_loss_delta'] if actor['icv']['count'] else None,
                native_fleet_saved_s=-actor['all']['time_loss_delta'] if actor['all']['count'] else None,
                cgc_icv_extra_s=assessment['icv_time_loss_vs_zero'],cgc_fleet_extra_s=assessment['all_time_loss_vs_zero'],
                cgc_wait_extra_s=assessment['icv_wait_vs_zero']))
        fields=('native_icv_saved_s','native_fleet_saved_s','cgc_icv_extra_s','cgc_fleet_extra_s','cgc_wait_extra_s')
        if any(s[k] is None or not np.isfinite(s[k]) for s in states for k in fields):
            result['missing']=mode+' paired finite efficiency metrics'
            return result
        means={k:float(np.mean([s[k] for s in states])) for k in fields}
        tested=states if per_direction else [means]
        # Only absorb floating-point roundoff at a declared noninferiority boundary.
        parity=all(s[k]<=margin+1e-12 for s in tested for k in fields[2:])
        native=means['native_icv_saved_s']>1e-12 and means['native_fleet_saved_s']>=-1e-12
        result['modes'][mode]=dict(directions=states,means=means,native_passed=native,cgc_passed=parity,
            passed=native and parity and all(s['protected'] for s in states))
    result['passed']=retained and all(s['passed'] for s in result['modes'].values())
    return result


def advance(stage, stage_episodes, history, minimum_episodes=24, consecutive=2, comparison=LEGACY_COMPARISON):
    rows=[r for r in history if r['stage']==stage]
    enough=stage_episodes>=minimum_episodes and len(rows)>=consecutive
    recent=rows[-consecutive:]
    if comparison != LEGACY_COMPARISON:
        if comparison not in NATIVE_COMPARISONS:
            raise ValueError('Unknown course comparison')
        episodes=[r['training_episodes'] for r in recent]
        if (enough and all(a<b for a,b in zip(episodes,episodes[1:]))
                and all(native_cgc_round(r,comparison)['passed'] for r in recent)):
            return stage+1
        return stage
    passed=enough and all(r['passed'] for r in recent)
    # Conflict-rich stages additionally need an actual ICV benefit, not merely
    # successful imitation of zero residuals, across both evaluation rounds.
    if passed and stage>=2:
        passed=all(r['mean_icv_gain_vs_zero']>=.10 and r['mean_all_gain_vs_zero']>=0 for r in recent)
        passed=passed and all(r.get('mean_stress_mean_icv_gain_vs_zero',.10)>=.10
            and r.get('mean_stress_mean_all_gain_vs_zero',0)>=0 for r in recent)
    return stage+1 if passed else stage


def validate_teacher(answer):
    if set(answer)!={'focus_variant','reason','observable_skill'}:raise ValueError('Unexpected teacher schema')
    v=answer['focus_variant']
    if type(v) is not int or not 0<=v<4:raise ValueError('Teacher can only select one allowed variant')
    if not all(isinstance(answer[k],str) and 0<len(answer[k])<=1200 for k in ('reason','observable_skill')):
        raise ValueError('Teacher must provide bounded, nonempty explanations')
    return answer
