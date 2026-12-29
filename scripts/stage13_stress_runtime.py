"""Adapters for perception experiments and the two generated topologies."""
from scripts.stage13_common import *
from scripts.stage13_runtime import demand,prepare_routes,config_for,safety_command
from types import SimpleNamespace
from collections import deque

def runtime_root(job):
    if job.get('topology'):
        from scripts.stage13_topology import topology_root
        return topology_root(job['topology'])
    return ROOT

def run_passive(root,config,method,case,directory,command_guard,profile=False,job=None):
    if job.get('topology'):
        from scripts.stage13_topology import run_passive as generic
        return generic(root,config,method,case,directory,command_guard,job)
    if not job.get('severity') or method=='NonCoop-Rule':
        from scripts.stage13_runtime import run_passive as original
        return original(root,config,method,case,directory,command_guard,profile,job)
    import libsumo
    from src.env.sumo_env import SumoEnv
    from src.baselines.max_pressure_signal import MaxPressureSignal
    from scripts.stage13_perception import Channel
    class Env(SumoEnv):
        def _libsumo_command(self,output):return command_guard(super()._libsumo_command(output),output,job)
    env=Env(ROOT);channel=None;pressure=None
    try:
        env.reset(config);channel=Channel(libsumo,job)
        class Sensors:
            def __getattr__(self,name):
                true=getattr(libsumo.vehicle,name)
                if name not in ('getDrivingDistance','getLanePosition','getSpeed'):return true
                def read(vid,*args):
                    t=int(round(libsumo.simulation.getTime()/.1));zs,zv=channel.noise(vid,t)
                    value=true(vid,*args)
                    if name=='getDrivingDistance':return value if value<0 else max(0.,value-channel.sigma_s*zs)
                    return max(0.,value+(channel.sigma_v*zv if name=='getSpeed' else channel.sigma_s*zs))
                return read
        api=SimpleNamespace(vehicle=Sensors(),lane=libsumo.lane,trafficlight=channel.proxy.trafficlight,simulation=libsumo.simulation)
        pressure=MaxPressureSignal(api);current=pressure.pressures;history=deque()
        pressure.pressures=lambda:history[0] if len(history)>channel.steps else ([0.]*4,[0]*4)
        while not env.done:
            now=libsumo.simulation.getTime();history.append(current())
            while len(history)>channel.steps+1:history.popleft()
            if int(round(now/.1))%2==0:pressure.step(now)
            env.step()
    finally:
        if channel:channel.close(directory/'perception_channel.json')
        env.close()
    if pressure:write(directory/'signal_transitions.json',pressure.transitions)
    return []

def install_metric_geometry(job):
    """Supply generated geometry to the same offline SSM implementation."""
    if not job.get('topology'):return
    from scripts import stage13_measurements as measures
    measures.ROOT=runtime_root(job)
