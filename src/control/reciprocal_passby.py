"""Bounded conflict-point DAG search with existing CGC certificates as authority.

This is optimal only within the enumerated, certified candidate set (at most
four orientations per small cluster), not a global traffic optimality claim.
Compatible movements have no graph edge and receive no new occupancy constraint.
"""
from __future__ import annotations
from dataclasses import replace
from itertools import combinations, permutations
import math
import random

from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator


def wm_relaxed_net_admissible(net, tail_gain, threshold, relaxation):
    """A zero allowance preserves both analytical benefit thresholds.

    The historical default allowance of 0.25 s retains the previous 0.2 s
    tail threshold. Smaller allowances cannot silently keep that relaxation.
    This only defines an efficiency candidate set; physical certificates are
    checked separately and are never relaxed here.
    """
    return (net >= max(0., threshold-relaxation)
            or tail_gain >= .4-min(.2, relaxation))


def wm_candidate_admissible(score, incumbent_score, margin):
    """Zero margin uses the analytical strictly improving candidate set.

    A positive margin retains the historical optional exploration corridor.
    Zero-gain commitments are excluded when that corridor is disabled.
    """
    return (score < incumbent_score-1e-8 if margin == 0.
            else score <= incumbent_score+margin)


def wm_choice_index(scores, *, improving_only=False):
    """Rank certified improvements without vetoing them in conservative mode.

    The incumbent remains index zero for the relative model score calculation.
    With a positive exploration margin, the historical veto rule is retained.
    """
    if len(scores) < (2 if improving_only else 1):
        raise ValueError('No eligible model-ranked candidate')
    if improving_only:
        return max(range(1,len(scores)),key=lambda i:float(scores[i]))
    selected=max(range(len(scores)),key=lambda i:float(scores[i]))
    return selected if float(scores[selected])-float(scores[0]) > 1e-6 else 0



def minimum_interference_split(deficit, leader_weight, follower_weight, rush_bound, yield_bound):
    """Exact two-variable quadratic allocation before kinematic certification.

    Minimize w_u*rush^2+w_v*yield^2 subject to rush+yield=deficit and
    the reachable timing bounds. The trajectory planner still has final say.
    """
    values=(deficit,leader_weight,follower_weight,rush_bound,yield_bound)
    if not all(math.isfinite(x) for x in values) or min(values)<0 or min(leader_weight,follower_weight)<=0:
        raise ValueError('Invalid bilateral split inputs')
    lo=max(0.,deficit-yield_bound);hi=min(deficit,rush_bound)
    if lo>hi+1e-9: return None
    rush=max(lo,min(hi,deficit*follower_weight/(leader_weight+follower_weight)))
    return -rush,deficit-rush

def conflict_clusters(controller, order, now, shadow=None):
    cfg=controller.gap_config
    active=[v for v in order if v.vehicle_type=='ICV' and not v.inside
            and not controller._committed(v) and v.vehicle_id not in controller.committed_certified]
    limit = getattr(cfg, 'reciprocal_active_limit', 0)
    if limit and len(active) > limit:
        # Bound optional optimization, never the baseline safety planning pass.
        # Pressure takes precedence; lane order remains the stable tie-breaker.
        counts = {}
        for v in active:
            if v.speed <= 3.:
                counts[v.connection.movement] = counts.get(v.connection.movement, 0) + 1
        def pressure(v):
            delay = max(0., shadow[v.vehicle_id][0].entry_time - shadow[v.vehicle_id][0].free_flow_entry_time) if shadow and v.vehicle_id in shadow else 0.
            return counts.get(v.connection.movement, 0) + delay
        selected = {v.vehicle_id for v in sorted(active, key=lambda v:-pressure(v))[:limit]}
        active = [v for v in active if v.vehicle_id in selected]
    edges=[]
    for u,v in combinations(active,2):
        points=controller.geometry.conflicts.get((u.connection.from_lane,v.connection.from_lane),())
        if u.connection.from_lane == v.connection.from_lane or not points: continue
        # Arrival at each swept zone entrance, not stop-line FIFO.
        from src.control.conflict_gap_controller import _travel_time
        tu,tv=controller._free_flow_time(u,now),controller._free_flow_time(v,now)
        if any(abs(tu+_travel_time(max(0.,su-bu-u.planning_hold),controller._inside_limit(u),cfg.icv_plan_acceleration_mps2,controller._inside_limit(u))
                   -tv-_travel_time(max(0.,sv-bv-v.planning_hold),controller._inside_limit(v),cfg.icv_plan_acceleration_mps2,controller._inside_limit(v)))<=cfg.reciprocal_window_s
               for su,sv,_m,bu,bv in points): edges.append((u.vehicle_id,v.vehicle_id))
    remaining=set(x for e in edges for x in e); clusters=[]
    while remaining:
        root=next(v.vehicle_id for v in active if v.vehicle_id in remaining)
        component={root}; changed=True
        while changed:
            enlarged=component | {x for e in edges if component.intersection(e) for x in e}
            changed=enlarged!=component; component=enlarged
        remaining-=component
        component_edges = [e for e in edges if set(e) <= component]
        if len(component) <= 4:
            cores = [component]
        else:
            lookup = {v.vehicle_id:v for v in active}
            arrival = {k:controller._free_flow_time(lookup[k], now) for k in component}
            starvation = {k:max(0., shadow[k][0].entry_time-shadow[k][0].free_flow_entry_time)
                          if shadow is not None and k in shadow else 0. for k in component}
            ranked = sorted(component_edges, key=lambda e: -(
                max(starvation[e[0]], starvation[e[1]]) - .5*abs(arrival[e[0]]-arrival[e[1]])))
            available = set(component); cores = []
            for edge in ranked:
                if not set(edge) <= available: continue
                core = set(edge)
                while len(core) < 4:
                    neighbors = [(abs(arrival[u]-arrival[v]), i, v if u in core else u)
                                 for i,(u,v) in enumerate(component_edges)
                                 if (u in core) != (v in core) and {u,v} <= available]
                    if not neighbors: break
                    core.add(min(neighbors)[2])
                cores.append(core); available -= core
            controller.reciprocal_stats['large_components'] += 1
            controller.reciprocal_stats['core_subgraphs'] += len(cores)
        for core in cores:
            clusters.append(([v for v in active if v.vehicle_id in core],
                             [e for e in component_edges if set(e) <= core]))
    budget = getattr(cfg, 'reciprocal_cluster_limit', 0)
    if budget and len(clusters) > budget:
        def overdue(cluster):
            return max((max(0., shadow[v.vehicle_id][0].entry_time-shadow[v.vehicle_id][0].free_flow_entry_time)
                        if shadow and v.vehicle_id in shadow else 0.) for v in cluster[0])
        clusters = sorted(clusters, key=lambda c:-overdue(c))[:budget]
    return clusters


def orientations(nodes, edges, k=4):
    if not 1<=k<=4: raise ValueError('K must be in [1,4]')
    seen=set(); result=[]
    for perm in permutations(nodes):
        rank={v.vehicle_id:i for i,v in enumerate(perm)}
        directed=tuple((u,v) if rank[u]<rank[v] else (v,u) for u,v in edges)
        if directed not in seen:
            result.append((perm,directed)); seen.add(directed)
    # For <=4 nodes enumerate first, then keep both reverse and forward modes.
    if len(result)>k:
        indices=[round(i*(len(result)-1)/(k-1)) for i in range(k)] if k>1 else [0]
        result=[result[i] for i in indices]
    return result


def features(controller, v, plan, shadow, vehicles):
    followers=controller._followers(v,vehicles)
    slack=controller.gap_config.courtesy_max_delay_s-(plan.entry_time-shadow.entry_time)
    deadline = controller.ncf_deadline.get(v.vehicle_id, plan.entry_time + 10)
    starvation = max(0., shadow.entry_time - shadow.free_flow_entry_time)
    if controller.gap_config.nrce_two_regime:
        deadline = min(deadline, controller._nrce_reference(v.vehicle_id) + controller.gap_config.nrce_deadline_budget_s)
        starvation = max(starvation, plan.entry_time - controller._nrce_reference(v.vehicle_id))
    return dict(distance=max(0.,v.planning_hold-v.s),speed=v.speed,
                icv_followers=sum(x.vehicle_type=='ICV' for x in followers),
                hdv_followers=sum(x.vehicle_type!='ICV' for x in followers),
                regret_slack=slack,ncf_slack=deadline-plan.entry_time,
                speed_drop=max(0.,shadow.entry_speed-plan.entry_speed),
                arrival_shift=plan.entry_time-plan.free_flow_entry_time,
                starvation_s=starvation)


def hdv_guard(controller, result, base, vehicles, now, shadow=None, persisted=False):
    """Conservative gap acceptance + learned intrusion + yield-chain regret.

    A following HDV is never asked to absorb an elective upstream ICV delay.
    For opposing yielding HDVs the complete earliest occupancy and learned
    intrusion probability must remain clear, even if statutory ROW favors ICV.
    """
    from src.control.hdv_yield_model import pair_features
    from src.control.conflict_gap_controller import _travel_time
    cfg=controller.gap_config
    shadow = base if shadow is None else shadow
    references = (shadow,) if persisted else (base, shadow)
    leaders=controller._lane_leaders(vehicles)
    trial_plans={k:r[0] for k,r in result.items()}; old_plans={k:r[0] for k,r in base.items()}
    for vid,(plan,_,_,_) in result.items():
        v=vehicles[vid]
        if any(plan.entry_time > ref[vid][0].entry_time+1e-8 for ref in references) and any(
                h.vehicle_type=='HDV' for h in controller._followers(v,vehicles)):
            return False
        for h in vehicles.values():
            if h.vehicle_type=='ICV': continue
            points=controller.geometry.conflicts.get((v.connection.from_lane,h.connection.from_lane),())
            if not points or not controller.geometry.yields(h.connection,v.connection): continue
            for si,sh,merge,bi,bh in points:
                if h.s>sh+bh+cfg.vehicle_length_m: continue
                start,end=controller._hdv_interval(h,sh,now,vehicles,buffer=bh)
                if controller.occupancy_model is not None:
                    _,_,cert_start,cert_end=controller._learned_interval(h,sh,bh,merge,now,vehicles,start,end)
                    start=min(start,cert_start); end=max(end,cert_end)
                start=min(start,now+_travel_time(sh-bh-h.s,h.speed,cfg.hdv_max_acceleration_mps2,cfg.maximum_speed_mps))
                arrival=plan.time_at(si-bi,now,v)
                clearance=plan.time_at(si+bi+cfg.vehicle_length_m,now,v)
                margin=max(cfg.pet_hdv_s,cfg.yield_chain_minimum_gap_s)
                if not (clearance+margin<=start or end+margin<=arrival): return False
                if h.vehicle_type == 'HDV' and controller.yield_model is not None:
                    f=pair_features(controller,h,v,plan,(sh,si,merge,bh,bi),now)
                    p=float(controller.yield_model.probability(f)[0])
                    if not math.isfinite(p) or p>=cfg.yield_intrusion_threshold: return False
    for reference in references:
        old_plans = {k:r[0] for k,r in reference.items()}
        old_controller=controller._priority_planner_copy()
        old_controller.plans=old_plans; old_controller.occupancy_cache={}
        for h in vehicles.values():
            if h.vehicle_type=='ICV': continue
            # Handed-back ICVs use the CGC gap-cliff bound against shadow only.
            if h.vehicle_type == 'NATIVE_ICV' and reference is not shadow: continue
            after,_=controller._waiter_departure(h,vehicles,now,trial_plans,leaders)
            before,_=old_controller._waiter_departure(h,vehicles,now,old_plans,leaders)
            bound = (cfg.cliff_veto_s if cfg.cliff_veto_s is not None else 1.5) if h.vehicle_type == 'NATIVE_ICV' else 1e-8
            if after > before + bound: return False
    return True


def dynamic_order_safe(controller, order, trial, shadow, vehicles, now):
    """The base ROW reversal receives the same physical/HDV protection as CP-DAG."""
    cfg = controller.gap_config
    def held(vehicle_id):
        if not (getattr(cfg, 'icv_upstream_hold_certificate_enabled', False)
                and getattr(controller, '_burst_members', ())):
            return False
        from src.control.upstream_hold_certificate import certified_hold
        return certified_hold(controller, vehicles[vehicle_id], trial[vehicle_id], now)
    for i, u in enumerate(order):
        if controller._committed(u):
            continue
        for v in order[i + 1:]:
            if not controller.geometry.conflicts.get((u.connection.from_lane, v.connection.from_lane)):
                continue
            if (controller.geometry.yields(u.connection, v.connection)
                    and u.distance <= cfg.certificate_activation_distance_m):
                plan, _, cert_ok, hard_ok = trial[u.vehicle_id]
                if not (plan.feasible and cert_ok and hard_ok) and not held(u.vehicle_id):
                    return False
    # Committed traffic retains every crossing certificate. A delayed upstream
    # follower may instead receive a checked one-step braking certificate;
    # this never authorizes crossing and retains all HDV protection below.
    if any((old[0].feasible and not trial[k][0].feasible)
           or (((old[2] and not trial[k][2]) or (old[3] and not trial[k][3])) and not held(k))
           for k, old in shadow.items()):
        return False
    return hdv_guard(controller, trial, shadow, vehicles, now, shadow)


def swept_separated(controller, result, vehicles, now, edges):
    cfg=controller.gap_config
    for u,v in edges:
        a,b=vehicles[u],vehicles[v]; pa,pb=result[u][0],result[v][0]
        # Use the same conservative clearance acceleration as CGC certification.
        slow=replace(pa,acceleration=pa.acceleration*cfg.certificate_acceleration_factor)
        for sa,sb,merge,ba,bb in controller.geometry.conflicts[(a.connection.from_lane,b.connection.from_lane)]:
            margin=cfg.merge_headway_s if merge else cfg.pet_icv_s
            if slow.time_at(sa+ba+cfg.vehicle_length_m,now,a)+margin+cfg.certificate_extra_margin_s > pb.time_at(sb-bb,now,b)+1e-8:
                return False
    return True


def geometric_deficit_s(controller, u, v, plans, now):
    """Required separation of unshifted swept-zone occupancy, in seconds."""
    cfg = controller.gap_config
    leader = plans[u.vehicle_id][0]
    leader = replace(leader, entry_time=leader.free_flow_entry_time)
    slow = replace(leader, acceleration=leader.acceleration * cfg.certificate_acceleration_factor)
    follower = plans[v.vehicle_id][0]
    follower = replace(follower, entry_time=follower.free_flow_entry_time)
    return max([0.] + [
        slow.time_at(su + bu + cfg.vehicle_length_m, now, u)
        + (cfg.merge_headway_s if merge else cfg.pet_icv_s)
        + cfg.certificate_extra_margin_s - follower.time_at(sv - bv, now, v)
        for su, sv, merge, bu, bv in controller.geometry.conflicts.get(
            (u.connection.from_lane, v.connection.from_lane), ())])


def earliest_entry(controller, vehicle, now):
    from src.control.conflict_gap_controller import _approach_free_time
    cfg = controller.gap_config
    return now + _approach_free_time(max(0., vehicle.planning_hold - vehicle.s), vehicle.speed,
        cfg.icv_max_acceleration_mps2, cfg.plan_deceleration_mps2,
        cfg.maximum_speed_mps, controller._inside_limit(vehicle))


def rejection(controller, result, current, shadow, vehicles, now, edges, persisted=False):
    cfg = controller.gap_config
    participants = {v for edge in edges for v in edge}
    if any(not result[v][0].feasible for v in participants):
        return 'certificate'
    if any((r[0].feasible and not result[k][0].feasible) or
           (r[2] and not result[k][2]) or (r[3] and not result[k][3])
           for reference in (current, shadow) for k, r in reference.items()):
        return 'lost_certificate'
    dt = float(controller.timing.vehicle_decision_interval)
    for u, v in edges:
        leader = vehicles[u]
        # Upstream staging keeps SUMO's native ROW. Only a near-entry
        # statutory reversal requires the active crossing certificate.
        near_entry = leader.inside or (
            leader.distance <= cfg.certificate_activation_distance_m
            and result[u][0].entry_time <= now + max(
                dt, max(0., leader.planning_hold - leader.s) / max(leader.speed, 1.)) + 2.)
        if (controller.geometry.yields(leader.connection, vehicles[v].connection)
                and near_entry and not (result[u][2] and result[u][3])):
            return 'certificate'
        if cfg.promotion_excludes_internal_wait and any(
                vehicles[k].connection.hold_point > 0. and not (result[k][2] and result[k][3])
                for k in (u, v)):
            return 'internal_wait'
    if not controller._regret_bounded(result, shadow, vehicles, now, protect_all=True):
        return 'regret'
    if not controller._nrce_deadlines_preserved(result, current, vehicles):
        return 'nrce_deadline'
    if any(result[k][0].entry_time - shadow[k][0].entry_time > min(cfg.courtesy_max_delay_s, cfg.reciprocal_max_yield_s) + 1e-8
           or (vehicles[k].s < vehicles[k].planning_hold and
               result[k][0].entry_time < earliest_entry(controller, vehicles[k], now) - 1e-8)
           for k in participants):
        return 'shift_bound'
    if any(result[k][0].entry_speed < min(cfg.reciprocal_min_entry_speed_mps, controller._inside_limit(vehicles[k]))
           and result[k][0].entry_speed < current[k][0].entry_speed - 1e-6 for k in participants):
        return 'rolling_speed'
    if not swept_separated(controller, result, vehicles, now, edges):
        return 'swept_pet'
    if not hdv_guard(controller, result, current, vehicles, now, shadow, persisted):
        return 'hdv_intrusion'
    if cfg.cliff_include_icv_waiters and cfg.cliff_veto_s is not None:
        if controller._creates_cliff(result, current, vehicles, now):
            return 'icv_gap_cliff'
        if cfg.nrce_enabled:
            for vid, item in result.items():
                if (vehicles[vid].vehicle_type == 'ICV' and vid in current
                        and item[0].entry_time > current[vid][0].entry_time + 1e-6
                        and item[0].entry_time > controller._nrce_reference(vid) + cfg.cliff_veto_s):
                    return 'icv_deadline'
    return None


def constrained_order(order, edges):
    """Stable topological order; fail closed if accumulated pairs form a cycle."""
    pending = list(order); result = []
    while pending:
        ids = {v.vehicle_id for v in pending}
        ready = next((v for v in pending if not any(b == v.vehicle_id and a in ids for a,b in edges)), None)
        if ready is None:
            raise ValueError('Reciprocal precedence cycle')
        result.append(ready); pending.remove(ready)
    return result


def adopt(controller, probe, result, edges):
    controller.predicted_intrusions = probe.predicted_intrusions
    controller.native_proxy_entry = probe.native_proxy_entry
    if probe._proxy_by_pass.get(id(result)) is not None:
        controller._proxy_by_pass[id(result)] = probe._proxy_by_pass[id(result)]
    controller.reciprocal_active = {v for edge in edges for v in edge}


def choose(controller, order, base, shadow, vehicles, now):
    cfg=controller.gap_config
    controller.reciprocal_active=set()
    stats=controller.reciprocal_stats
    operator=controller.dynamic_row_operator
    current=base; applied=list(order); adopted_shifts={}; adopted_edges=()
    # A separate deterministic stream per physical controller tick.
    tick_index = int(round(now / controller.timing.vehicle_decision_interval))
    explore_rng = random.Random(cfg.reciprocal_explore_seed + tick_index) if cfg.reciprocal_explore_prob else None
    # A pair survives commitment, but never survives a failed fresh safety check.
    pairs = getattr(controller, 'reciprocal_pairs', set())
    targets = getattr(controller, 'reciprocal_rush_targets', {})
    live = []
    for u, v in sorted(pairs, key=lambda e: tuple(next((i for i,x in enumerate(order) if x.vehicle_id == k), len(order)) for k in e)):
        if u not in current or v not in current:
            continue
        points = controller.geometry.conflicts.get((vehicles[u].connection.from_lane, vehicles[v].connection.from_lane), ())
        if not points or all(vehicles[u].s > su + bu + cfg.vehicle_length_m for su, _, _, bu, _ in points):
            continue
        trial_edges = tuple(live) + ((u, v),)
        try:
            trial_order = constrained_order(applied, trial_edges)
            probe = controller._priority_planner_copy()
            probe._reciprocal_shifts = dict(adopted_shifts)
            probe._reciprocal_targets = {a: targets[a] for a, _ in trial_edges if a in targets}
            result = probe._plan_pass(trial_order, vehicles, now)
            reason = rejection(probe, result, current, shadow, vehicles, now, trial_edges, persisted=True)
        except (ValueError, ArithmeticError):
            reason = 'persistence_error'
        if reason:
            stats['persistence_dropped_' + reason] += 1
            continue
        live.append((u, v)); applied = trial_order; current = result
        adopt(controller, probe, result, live)
        stats['persisted'] += 1
    adopted_edges = tuple(live)
    controller.reciprocal_pairs = set(live)
    controller.reciprocal_rush_targets = {u: targets[u] for u, _ in live if u in targets}
    for nodes,edges in conflict_clusters(controller,applied,now,shadow):
        stats['clusters']+=1
        node_ids={v.vehicle_id for v in nodes}
        positions=[i for i,v in enumerate(applied) if v.vehicle_id in node_ids]
        candidates=[]
        def objective(result):
            score=0.
            for vid,(plan,*_) in result.items():
                feat=features(controller,vehicles[vid],plan,shadow[vid][0],vehicles)
                score+=operator.vehicle_interference_weight(feat)*(feat['arrival_shift']**2+.1*feat['speed_drop']**2)
                score+=.05/(.1+max(0.,feat['regret_slack']))+.05/(.1+max(0.,feat['ncf_slack']))
            return score
        def cluster_score(plan_result, local_directed_edges):
            return objective(plan_result) - sum(operator.cooperative_priority_bonus(
                features(controller, vehicles[u], plan_result[u][0], shadow[u][0], vehicles),
                features(controller, vehicles[v], plan_result[v][0], shadow[v][0], vehicles),
                geometric_deficit_s(controller, vehicles[u], vehicles[v], current, now))
                for u, v in local_directed_edges)
        def signature(plan_order, plan_result):
            return (tuple(v.vehicle_id for v in plan_order if v.vehicle_id in node_ids),
                    tuple(round(float(plan_result[k][0].entry_time), 4) for k in sorted(node_ids)))
        try:
            incumbent_local_edges = tuple((u,v) for u,v in adopted_edges if u in node_ids and v in node_ids)
            incumbent_score=cluster_score(current, incumbent_local_edges)
            incumbent_sig=signature(applied, current)
            candidate_by_sig={}
            for permutation,directed in orientations(nodes,edges):
                trial_order=applied.copy()
                for i,v in zip(positions,permutation): trial_order[i]=v
                # Split the predicted gap deficit jointly. CGC then finds the
                # first reachable follower slot with its unchanged PET windows.
                shifts={v.vehicle_id:0. for v in nodes}
                for u,v in directed:
                    fu=features(controller,vehicles[u],current[u][0],shadow[u][0],vehicles)
                    fv=features(controller,vehicles[v],current[v][0],shadow[v][0],vehicles)
                    deficit=geometric_deficit_s(controller, vehicles[u], vehicles[v], current, now)
                    vehicle=vehicles[u]
                    earliest=earliest_entry(controller,vehicle,now)
                    rush_bound=min(cfg.reciprocal_max_rush_s,max(0.,controller._free_flow_time(vehicle,now)-earliest))
                    allocation=minimum_interference_split(deficit,operator.vehicle_interference_weight(fu),
                        operator.vehicle_interference_weight(fv),rush_bound,cfg.reciprocal_max_yield_s)
                    split=operator.pair_split_preference(fu,fv,deficit)
                    # Analytical .5 keeps the quadratic minimizer. Learned
                    # preference may tilt the proposal, never its certificates.
                    requested=(-allocation[0] if allocation else rush_bound)*2*split
                    shifts[u]=min(shifts[u],-min(rush_bound,requested))
                probe=controller._priority_planner_copy()
                probe._reciprocal_shifts={**adopted_shifts, **shifts}
                probe._reciprocal_targets = dict(controller.reciprocal_rush_targets)
                try:
                    trial_order = constrained_order(trial_order, adopted_edges + directed)
                except ValueError:
                    stats['rejected_cycle'] += 1
                    continue
                result=probe._plan_pass(trial_order,vehicles,now)
                stats['candidates']+=1
                reason=rejection(probe,result,current,shadow,vehicles,now,adopted_edges+directed)
                if reason:
                    stats['rejected_'+reason]+=1; continue
                # Opt-in: a new upstream edge is a commitment even when this
                # frame's times agree. Persisted identical edges are duplicates.
                max_shift=max(abs(float(result[k][0].entry_time)-float(current[k][0].entry_time)) for k in node_ids)
                if max_shift <= 1e-3 and (not cfg.reciprocal_upstream_precommit
                                         or set(directed).issubset(adopted_edges)):
                    stats['skipped_noop_candidate'] += 1
                    continue
                sig=signature(trial_order, result)
                score=cluster_score(result, directed)
                wm_only_corridor=False
                new_reversal = any((u,v) not in adopted_edges and controller.geometry.yields(
                    vehicles[u].connection, vehicles[v].connection) for u,v in directed)
                if new_reversal:
                    threshold = cfg.reciprocal_min_net_benefit_s
                    if cfg.dynamic_row_operator_path:
                        threshold = max(operator.net_benefit_threshold_s(
                            features(controller,vehicles[u],result[u][0],shadow[u][0],vehicles),
                            features(controller,vehicles[v],result[v][0],shadow[v][0],vehicles),
                            geometric_deficit_s(controller,vehicles[u],vehicles[v],current,now)) for u,v in directed)
                    net = sum(current[k][0].entry_time-result[k][0].entry_time for k in node_ids)
                    old_tail = max(shadow[k][0].entry_time-shadow[k][0].free_flow_entry_time for k in node_ids)
                    new_tail = max(result[k][0].entry_time-result[k][0].free_flow_entry_time for k in node_ids)
                    physically_net_admissible = net >= threshold or old_tail-new_tail >= .4
                    if not physically_net_admissible:
                        if cfg.wm_counterfactual_scorer_enabled and wm_relaxed_net_admissible(
                                net, old_tail-new_tail, threshold, cfg.wm_net_benefit_relax_s):
                            wm_only_corridor=True
                        else:
                            stats['rejected_net_benefit'] += 1
                            continue
                candidate=dict(order=trial_order,result=result,shifts=probe._reciprocal_shifts,
                    score=score,edges=adopted_edges+directed,probe=probe,wm_only_corridor=wm_only_corridor)
                if sig in candidate_by_sig:
                    stats['deduplicated_candidate'] += 1
                if sig not in candidate_by_sig or score < candidate_by_sig[sig]['score']:
                    candidate_by_sig[sig]=candidate
            candidates=list(candidate_by_sig.values())
            incumbent = dict(order=applied,result=current,shifts=dict(adopted_shifts),
                             score=incumbent_score,edges=adopted_edges,probe=controller)
            improving=[c for c in candidates if not c['wm_only_corridor'] and c['score'] < incumbent_score-1e-8]
            physical_choice=min(improving,key=lambda c:c['score']) if improving else incumbent
            chosen=physical_choice
            if cfg.wm_counterfactual_scorer_enabled:
                qualified=[c for c in candidates if wm_candidate_admissible(
                    c['score'], incumbent_score, cfg.wm_candidate_margin)]
                if not qualified: continue
                batch = [incumbent, *qualified]
                if controller.counterfactual_ranker is None:
                    stats['wm_unavailable'] += 1
                else:
                    try:
                        scores=controller.counterfactual_ranker(batch, now=now)
                        if len(scores)!=len(batch) or not all(math.isfinite(float(x)) for x in scores):
                            raise ValueError('Invalid counterfactual scores')
                        selected=wm_choice_index(scores, improving_only=cfg.wm_candidate_margin == 0.)
                        chosen=batch[selected]
                        stats['wm_ranked_clusters'] += 1
                        stats['wm_changed_choice_count'] += int(chosen is not physical_choice)
                        stats['wm_vetoed_count'] += int(chosen is incumbent and physical_choice is not incumbent)
                        stats['wm_promoted_count'] += int(chosen is not incumbent and physical_choice is incumbent)
                        stats['wm_reranked_count'] += int(chosen is not incumbent and physical_choice is not incumbent and chosen is not physical_choice)
                    except (ValueError, ArithmeticError):
                        stats['wm_physical_fallback'] += 1
            if explore_rng is not None and explore_rng.random() < cfg.reciprocal_explore_prob:
                # Collection only. Every member already passed all certificates.
                pool=[incumbent, *[c for c in candidates if not c['wm_only_corridor']]]
                chosen=explore_rng.choice(pool)
                stats['explored_clusters'] += 1
                stats['exploration_changed_choice'] += int(chosen is not physical_choice)
            if chosen is incumbent: continue
            applied=chosen['order']; current=chosen['result']; probe=chosen['probe']
            adopted_shifts.update(chosen['shifts']); adopted_edges=chosen['edges']
            adopt(controller, probe, current, adopted_edges)
            controller.reciprocal_pairs = set(adopted_edges)
            for u, _ in adopted_edges:
                controller.reciprocal_rush_targets.setdefault(u, current[u][0].entry_time)
            stats['accepted']+=1
        except (ValueError,ArithmeticError):
            stats['operator_or_scorer_error']+=1
    return applied,current
