"""Full trajectory recording for native, demand-tuned and pressure baselines."""
from pathlib import Path
import json
import time
from scripts.stage10_benchmark import sha,write


def run_passive(root,config,method,case,directory,command_guard,profile=False):
    import libsumo
    from src.env.sumo_env import SumoEnv
    from src.baselines.max_pressure_signal import MaxPressureSignal
    from scripts.stage12_signal import timing_xml
    signals=('Signal-Control','Max-Pressure')
    if method not in ('NonCoop-Rule',*signals):raise ValueError(method)
    parameters=None
    if method=='Signal-Control':
        plans=json.loads((root/'stage12_evidence/signal_plans_frozen.json').read_text())
        assert sha(root/'stage12_evidence/signal_tuning_table.json')==plans['table_sha256']
        parameters=tuple(plans['plans'][str(case[0])]['parameters'])
    class PassiveEnv(SumoEnv):
        def _libsumo_command(self,output):
            command=super()._libsumo_command(output)
            if method=='Signal-Control':
                additional=Path(output)/'signal_timing.add.xml'
                timing_xml(parameters,additional)
                assert '--additional-files' not in command
                command+=['--additional-files',str(additional)]
            return command_guard(command,output)
    env=PassiveEnv(root);transitions=[];latencies=[];pressure=None
    try:
        env.reset(config)
        if method=='Signal-Control':libsumo.trafficlight.setProgram('82','stage12_tuned')
        elif method=='Max-Pressure':pressure=MaxPressureSignal(libsumo)
        while not env.done:
            now=libsumo.simulation.getTime()
            if pressure is not None:
                tick=time.perf_counter();pressure.step(now)
                if profile:latencies.append(dict(t=now,scope='signal',ms=1000*(time.perf_counter()-tick)))
            elif method=='Signal-Control':
                state=libsumo.trafficlight.getRedYellowGreenState('82')
                if not transitions or transitions[-1]['state']!=state:
                    transitions.append(dict(time=now,state=state,phase=libsumo.trafficlight.getPhase('82')))
            env.step()
    finally:
        env.close()
    if method in signals:
        write(directory/'signal_transitions.json',pressure.transitions if pressure is not None else transitions)
    if profile and method!='Max-Pressure':
        write(directory/'latency_unavailable.json',dict(
            reason='Native SUMO control is embedded in simulation stepping; no separate client-side decision time is observable.'))
    return latencies
