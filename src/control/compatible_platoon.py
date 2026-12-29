"""Pressure-triggered, finite ICV batches; geometric certificates stay authoritative."""
from collections import defaultdict


def promote(controller, order, now, max_size=6, queue_threshold=3, overdue_s=5.):
    """Return preferred ordering and edges, always behind committed/lane leaders.

    A burst snapshots at most six identities; new arrivals cannot extend it.
    Identity is used only for persistent membership, never for traffic priority.
    All movement compatibility comes from the live junction conflict geometry.
    """
    if not controller.gap_config.icv_dynamic_row_enabled:
        return list(order), []
    live = {v.vehicle_id:v for v in order}
    arrival = getattr(controller, '_burst_free_arrival', {})
    arrival = {k:t for k,t in arrival.items() if k in live}
    for v in order:
        arrival.setdefault(v.vehicle_id, controller._free_flow_time(v, now))
    controller._burst_free_arrival = arrival
    members = getattr(controller, '_burst_members', ())
    members = tuple(k for k in members if k in live and not live[k].inside)
    since = getattr(controller, '_burst_started', now)
    # Finite service cap prevents a blocked burst retaining ROW indefinitely.
    if now - since >= 12.:
        members = ()
    queues = defaultdict(list)
    for v in order:
        if (v.vehicle_type == 'ICV' and not controller._committed(v)
                and not v.inside and v.distance <= 80. and v.speed <= 3.):
            queues[v.connection.movement].append(v)
    if not members:
        def score(m):
            q = queues[m]
            overdue = max(max(0.,now-arrival[v.vehicle_id]) for v in q)
            return overdue + len(q), overdue
        candidates = [m for m,q in queues.items()
                      if len(q) >= queue_threshold or score(m)[1] >= overdue_s]
        if candidates:
            lead = max(candidates, key=lambda m:score(m)[0])
            movements = [lead]
            for m in sorted(queues, key=lambda m:-score(m)[0]):
                if m == lead:
                    continue
                if all(not controller.geometry.conflicts.get((u.connection.from_lane,v.connection.from_lane))
                       for n in movements for u in queues[n] for v in queues[m]):
                    movements.append(m)
            # Round-robin compatible movement heads so both sides share a burst.
            pending = {m:sorted(queues[m],key=lambda v:(-v.s,arrival[v.vehicle_id])) for m in movements}
            selected = []
            while len(selected)<max_size and any(pending.values()):
                for m in movements:
                    if pending[m] and len(selected)<max_size:
                        selected.append(pending[m].pop(0))
            members = tuple(v.vehicle_id for v in selected)
            controller._burst_started = now
    controller._burst_members = members
    if not members:
        return list(order), []
    selected = set(members)
    preferred = sorted(order, key=lambda v:(not controller._committed(v),v.vehicle_id not in selected))
    edges = [(u.vehicle_id,v.vehicle_id) for u in preferred if u.vehicle_id in selected
             for v in preferred if v.vehicle_id not in selected and not controller._committed(v)
             and u.connection.from_lane != v.connection.from_lane
             and controller.geometry.conflicts.get((u.connection.from_lane,v.connection.from_lane))]
    return preferred, edges
