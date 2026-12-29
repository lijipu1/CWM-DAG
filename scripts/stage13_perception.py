"""Noisy observed states and exact FIFO observation/actuation delay.

Only the controller receives this adapter. SUMO, physical event supervision,
vehicle denominators, and scientific trajectory recording use ground truth.
"""
from scripts.stage13_common import *
from scripts.stage13_protocol import LEVELS
from collections import deque,Counter
from dataclasses import replace
from types import SimpleNamespace
import numpy as np

class Channel:
    def __init__(self,api,job):
        self.api=api;self.job=job;self.sigma_s,self.sigma_v,self.delay=LEVELS[job['severity']]
        self.steps=round(self.delay/.1);assert abs(self.steps*.1-self.delay)<1e-12
        self.frames=deque();self.commands=deque();self.stats=Counter();self.factors={};self.types={};self.noises={};self.shapes={}
        self.observed={};self.now=0.;self.proxy=SimpleNamespace(vehicle=self.Vehicle(self),
            lane=api.lane,vehicletype=api.vehicletype,simulation=api.simulation,trafficlight=self.Lights(self))
        self.original_step=api.simulationStep
        def step(*a,**kw):self.flush();return self.original_step(*a,**kw)
        api.simulationStep=step

    def noise(self,vid,tick):
        if vid not in self.noises:
            # A generic identity-indexed measurement stream gives paired methods
            # the same errors without granting any vehicle a special action.
            seed=int.from_bytes(hashlib.sha256((str(self.job['case'][2])+'|'+vid).encode()).digest()[:8],'little')
            self.noises[vid]=np.random.default_rng(seed).normal(size=(8402,2))
        return self.noises[vid][tick]

    def observe(self,kw):
        self.now=float(kw['simulation_time']);tick=int(round(self.now/.1));states=[]
        for state in kw['vehicle_states']:
            self.types[state.vehicle_id]=state.vehicle_type
            if state.vehicle_id not in self.factors:self.factors[state.vehicle_id]=self.api.vehicle.getSpeedFactor(state.vehicle_id)
            if self.sigma_s==self.sigma_v==0:states.append(state);continue
            zs,zv=self.noise(state.vehicle_id,tick);ds=self.sigma_s*zs
            if state.lane_id not in self.shapes:
                xy=np.asarray(self.api.lane.getShape(state.lane_id),dtype=float)
                distances=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
                self.shapes[state.lane_id]=(xy,distances,self.api.lane.getLength(state.lane_id))
            xy,distances,length=self.shapes[state.lane_id];pos=max(0.,min(length,state.lane_position+ds));along=pos/length*distances[-1]
            old_along=state.lane_position/length*distances[-1]
            px=state.x+float(np.interp(along,distances,xy[:,0])-np.interp(old_along,distances,xy[:,0]))
            py=state.y+float(np.interp(along,distances,xy[:,1])-np.interp(old_along,distances,xy[:,1]))
            states.append(replace(state,lane_position=pos,x=px,y=py,speed=max(0.,state.speed+self.sigma_v*zv),
                distance_to_stop_line=max(0.,state.distance_to_stop_line-ds) if state.distance_to_stop_line is not None else None))
        frame=dict(kw,vehicle_states=states)
        # Leader identity is topology information; gap/speed are observed from
        # the same noisy frame rather than a true-position shortcut.
        noisy={s.vehicle_id:s for s in states};truth={s.vehicle_id:s for s in kw['vehicle_states']};leaders={}
        for vid,value in kw.get('leader_info',{}).items():
            leader,gap=value
            if gap is not None and vid in noisy and leader in noisy:
                ds_lead=noisy[leader].lane_position-truth[leader].lane_position
                ds_ego=noisy[vid].lane_position-truth[vid].lane_position
                leaders[vid]=(leader,max(0.,gap+ds_lead-ds_ego))
            else:leaders[vid]=value
        frame['leader_info']=leaders
        self.frames.append((self.now,frame))
        while len(self.frames)>self.steps+1:self.frames.popleft()
        if len(self.frames)<=self.steps:
            frame=dict(kw,vehicle_states=[],leader_info={},arrived=[],teleported=[],collided=[])
        else:
            source_time,frame=self.frames[0]
            self.stats['observation_frames']+=1
            self.stats['observation_age_steps_sum']+=int(round((self.now-source_time)/.1))
            frame=dict(frame,simulation_time=self.now)
        self.observed={s.vehicle_id:s for s in frame['vehicle_states']}
        return frame

    def queue(self,domain,name,args,kw):
        self.stats['commands_issued']+=1
        if domain=='vehicle':
            vid=args[0];kind=self.types.get(vid)
            assert kind=='ICV','Noise/latency adapter must never issue HDV commands'
        due=float(self.api.simulation.getTime())+self.delay
        self.commands.append((due,domain,name,args,kw))
        if self.steps==0:self.flush()

    def flush(self):
        now=float(self.api.simulation.getTime());live=None
        while self.commands and self.commands[0][0]<=now+1e-9:
            due,domain,name,args,kw=self.commands.popleft()
            if domain=='vehicle':
                if live is None:live=set(self.api.vehicle.getIDList())
                if args[0] not in live:self.stats['commands_to_departed_dropped']+=1;continue
            getattr(getattr(self.api,domain),name)(*args,**kw)
            self.stats['commands_delivered']+=1

    def close(self,path):
        self.api.simulationStep=self.original_step
        write(path,dict(severity=self.job['severity'],sigma_s_m=self.sigma_s,sigma_v_mps=self.sigma_v,
            observation_delay_steps=self.steps,actuation_delay_steps=self.steps,physics_step_s=.1,
            statistics=dict(self.stats),pending_commands_at_end=len(self.commands),ground_truth_physics_unchanged=True))

    class Vehicle:
        def __init__(self,channel):self.c=channel
        def __getattr__(self,name):
            c=self.c
            if name.startswith(('set','change','slowDown','resume','moveTo')):
                return lambda *a,**kw:c.queue('vehicle',name,a,kw)
            if name=='getSpeedFactor':return lambda vid:c.factors[vid]
            if name=='getIDList':return lambda:list(c.observed)
            attributes={'getTypeID':'vehicle_type','getLaneID':'lane_id','getRoadID':'edge_id',
                'getLanePosition':'lane_position','getSpeed':'speed','getAcceleration':'acceleration',
                'getWaitingTime':'waiting_time','getTimeLoss':'time_loss'}
            if name in attributes:return lambda vid:getattr(c.observed[vid],attributes[name])
            if name=='getPosition':return lambda vid:(c.observed[vid].x,c.observed[vid].y)
            return getattr(c.api.vehicle,name)

    class Lights:
        def __init__(self,channel):self.c=channel
        def __getattr__(self,name):
            if name.startswith('set'):return lambda *a,**kw:self.c.queue('trafficlight',name,a,kw)
            return getattr(self.c.api.trafficlight,name)
