"""Executable FIFO, zero-noise identity, and structural-module assertions."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import *
from scripts.stage13_perception import Channel
from scripts.stage13_protocol import LEVELS,config,DEV_GRID
from src.env.state_reader import VehicleState
from types import SimpleNamespace
from dataclasses import replace

def verify():
 environment();memory_gate();reports=[]
 for level,(_,_,delay) in LEVELS.items():
  time=[0.];delivered=[];live=['test']
  api=SimpleNamespace(simulation=SimpleNamespace(getTime=lambda:time[0]),
    vehicle=SimpleNamespace(getIDList=lambda:live,getSpeedFactor=lambda v:1.,getTypeID=lambda v:'ICV',setSpeed=lambda *a:delivered.append((time[0],a))),
    lane=SimpleNamespace(getLength=lambda l:100.,getShape=lambda l:[(0.,0.),(100.,0.)]),vehicletype=None,trafficlight=SimpleNamespace())
  api.simulationStep=lambda:time.__setitem__(0,round(time[0]+.1,10))
  channel=Channel(api,dict(severity=level,case=[1200,.4,601]))
  source=[];ages=[]
  for tick in range(8):
   state=VehicleState(time[0],'test','ICV','E_S','E','S','edge','lane',30.,30.,0.,5.,0.,0.,0.,False,70.)
   source.append(state)
   observed=channel.observe(dict(simulation_time=time[0],vehicle_states=[state],leader_info={},arrived=[],teleported=[],collided=[]))
   if tick>=channel.steps:
    assert abs(time[0]-observed['vehicle_states'][0].simulation_time-delay)<1e-9
    ages.append(time[0]-observed['vehicle_states'][0].simulation_time)
    assert channel.proxy.vehicle.getSpeed('test')==observed['vehicle_states'][0].speed
    assert channel.proxy.vehicle.getLanePosition('test')==observed['vehicle_states'][0].lane_position
   if level=='L0_Ideal':assert observed['vehicle_states'][0] is state
   if tick==0:channel.proxy.vehicle.setSpeed('test',7.)
   api.simulationStep()
  assert len(delivered)==1 and abs(delivered[0][0]-delay)<1e-9
  live.clear();channel.proxy.vehicle.setSpeed('test',4.)
  for _ in range(channel.steps+1):api.simulationStep()
  assert len(delivered)==1 and channel.stats['commands_to_departed_dropped']==1
  channel.types['human']='HDV'
  try:channel.proxy.vehicle.setSpeed('human',4.)
  except AssertionError:pass
  else:raise AssertionError('HDV command was accepted')
  path=OUT/'adapter_tests'/(level+'.json');channel.close(path)
  reports.append(dict(level=level,observation_ages_s=ages,actual_delivery_s=delivered[0][0],expected_delay_s=delay,passed=True))
 for i in range(7):
  c=config('V'+str(i),DEV_GRID[0]);assert c['icv_compatible_burst_enabled']==(i>=4)
  assert c['reciprocal_upstream_precommit']==(i>=2) and c['nrce_enabled']==(i>=3)
  assert c['wm_counterfactual_scorer_enabled']==(i>=6)
 assert config('V6-noOcc',DEV_GRID[0])['occupancy_model_path'] is None
 assert config('V6-noNCF',DEV_GRID[0])['ncf_model_path'] is None
 result=dict(passed=True,fifo_checks=reports,zero_noise_identity=True,module_alignment=True,
     dynamic_getters_use_delayed_observations=True,departed_command_dropping=True,hdv_command_rejection=True,
     source_sha256=sha(__file__),dependency_sha256={n:sha(ROOT/'scripts'/n) for n in ('stage13_perception.py','stage13_protocol.py')})
 write(EVIDENCE/'adapter_verification.json',result);print('Adapter checks passed')

if __name__=='__main__':verify()
