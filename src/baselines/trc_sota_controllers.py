"""Stage 9 literature-inspired controllers under the unchanged SUMO safety stack.

NonCoop-Rule is uncontrolled statutory rule-following, including at p=1.
These are shared-environment adaptations, not original authors' implementations.
Vehicle identities are bookkeeping keys only, never policy features.
"""
from src.control.conflict_gap_controller import ConflictGapController
from src.baselines.rule_controller import RuleController


def conflict_levels(ordered, conflicts):
    """Earliest depth after every conflicting predecessor; same lane is ordered."""
    levels = []
    for i, v in enumerate(ordered):
        lane = v.connection.from_lane
        predecessors = [j for j, w in enumerate(ordered[:i])
                        if lane == w.connection.from_lane or
                        conflicts.get((lane, w.connection.from_lane)) or
                        conflicts.get((w.connection.from_lane, lane))]
        levels.append(1 + max((levels[j] for j in predecessors), default=-1))
    return levels


class FCFSController(ConflictGapController):
    """AIM request-time FCFS under the shared physical reservation safety stack.

    Timestamp and initial distance are immutable during a request's lifetime.
    The shared planner enforces swept occupancy; the registered 1.5 s corridor
    margin is separate from the request ordering protocol.
    """
    def _reservation_window_start(self, start):
        # An accepted earlier request cannot be overtaken through a front gap.
        # Negative infinity disallows the before-window branch of gap planning.
        return -float('inf')

    def reset(self):
        super().reset()
        self.request_arrival_time: dict[str, tuple[float, float]] = {}

    def _planning_order(self, managed, now):
        live = {v.vehicle_id for v in managed}
        arrivals = getattr(self, 'request_arrival_time', {})
        self.request_arrival_time = {k: t for k, t in arrivals.items() if k in live}
        for v in managed:
            self.request_arrival_time.setdefault(v.vehicle_id, (now, v.distance))
        return sorted(managed, key=lambda v: (not self._committed(v),
                      *self.request_arrival_time[v.vehicle_id], v.vehicle_id))


class VirtualPlatoonController(FCFSController):
    """Conflict-free tree levels with a shared virtual release clock per level.

The predecessor with maximal depth defines the tree parent. Independent
movements share a level. This implements the requested depth-level adaptation;
it does not reproduce Xu et al.'s distributed feedback gains or stability proof.
"""
    virtual_headway_s = 1.5

    def _planning_order(self, managed, now):
        ordered = super()._planning_order(managed, now)
        levels = conflict_levels(ordered, self.geometry.conflicts)
        self.virtual_levels = {v.vehicle_id: k for v, k in zip(ordered, levels)}
        return sorted(ordered, key=lambda v: (not self._committed(v),
                      self.virtual_levels[v.vehicle_id], *self.request_arrival_time[v.vehicle_id], v.vehicle_id))

    def _plan_pass(self, order, vehicles, now):
        self.plans = {}; result = {}; previous_level_end = now
        if self.gap_config.native_proxy_adopted_only:
            self._pass_proxy = {}
        levels = conflict_levels(order, self.geometry.conflicts)
        for level in sorted(set(levels)):
            members = [v for v,k in zip(order, levels) if k == level]
            release = max([previous_level_end] + [self._free_flow_time(v, now) for v in members])
            latest = release
            for v in members:
                self._reciprocal_shifts = {v.vehicle_id: max(0., release-self._free_flow_time(v,now))}
                item = self._plan_vehicle(v, vehicles, now)
                self.plans[v.vehicle_id] = item[0]; result[v.vehicle_id] = item
                latest = max(latest, item[0].entry_time)
            previous_level_end = latest + self.virtual_headway_s
        self._reciprocal_shifts = None
        if self._pass_proxy is not None:
            self._proxy_by_pass[id(result)] = self._pass_proxy; self._pass_proxy = None
        return result


class VirtualPhaseController(RuleController):
    """Existing VirtualPhaseGenerator / RulePhaseSelector, no HDV commands."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.coordination_mode != 'virtual_phase':
            raise ValueError('VTL-Phase requires genuine virtual_phase coordination')
        if self.hdv_execution_mode != 'sumo_native':
            raise ValueError('HDVs must retain independent statutory control')
