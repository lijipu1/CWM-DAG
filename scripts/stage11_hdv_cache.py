"""Reuse immutable HDV projections within one observation, without policy changes."""
from functools import wraps


def install():
    from src.baselines.rule_controller import RuleController
    if getattr(RuleController._hdv_states, '_stage11_cached', False):
        return
    original = RuleController._hdv_states
    observe = RuleController.observe

    @wraps(observe)
    def observed(self, **kwargs):
        self._stage11_hdv_projection = None
        return observe(self, **kwargs)

    @wraps(original)
    def states(self, simulation_time):
        key = (simulation_time, id(self.state_by_vehicle),
               id(self.leader_info_by_vehicle), frozenset(self.emergency_vehicle_ids))
        cached = getattr(self, '_stage11_hdv_projection', None)
        if cached is None or cached[0] != key:
            cached = (key, tuple(original(self, simulation_time)))
            self._stage11_hdv_projection = cached
        # Each caller still owns its list. HDVState itself is frozen.
        return list(cached[1])

    states._stage11_cached = True
    RuleController.observe = observed
    RuleController._hdv_states = states
