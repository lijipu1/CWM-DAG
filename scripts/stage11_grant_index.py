"""Index grant bookkeeping without changing validity, priority or grant objects."""
from functools import wraps


def install():
    from src.phase.grant_manager import GrantManager,GRANT_ACTIVE,GRANT_REVOKED,GRANT_CONSUMED
    if getattr(GrantManager.active_grant_for,'_stage11_indexed',False):return
    reset=GrantManager.reset;new=GrantManager._new_grant
    @wraps(reset)
    def reset_index(self):
        self._stage11_grant_index=None
        return reset(self)
    @wraps(new)
    def new_grant(self,**kwargs):
        self._stage11_grant_index=None
        return new(self,**kwargs)
    def matching(self,vehicle_id):
        key=(id(self.grants),len(self.grants))
        cached=getattr(self,'_stage11_grant_index',None)
        if cached is None or cached[0]!=key:
            index={}
            for grant in self.grants.values():index.setdefault(grant.vehicle_id,[]).append(grant)
            cached=(key,index);self._stage11_grant_index=cached
        return cached[1].get(vehicle_id,())
    def active(self,vehicle_id,simulation_time):
        # References retain every status/retiming mutation. Insertion order is
        # identical to the original scan, including overlapping valid grants.
        return next((g for g in matching(self,vehicle_id) if g.valid_at(simulation_time)),None)
    def indicator(self,vehicle_id,simulation_time):
        return int(active(self,vehicle_id,simulation_time) is not None)
    def consumed(self,vehicle_id):
        return any(g.grant_status==GRANT_CONSUMED for g in matching(self,vehicle_id))
    def revoke(self,vehicle_id,reason):
        for grant in matching(self,vehicle_id):
            if grant.grant_status==GRANT_ACTIVE:
                grant.grant_status=GRANT_REVOKED;grant.revoke_reason=reason
    active._stage11_indexed=True
    GrantManager.reset=reset_index;GrantManager._new_grant=new_grant
    GrantManager.active_grant_for=active
    GrantManager.g_i=indicator;GrantManager._already_consumed=consumed;GrantManager.revoke=revoke
