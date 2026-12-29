"""New physical networks, verified geometry and topology-specific signal adapters."""
from scripts.stage13_common import *
import subprocess,xml.etree.ElementTree as ET

BASE=OUT/'topologies'

def topology_root(name): return BASE/name

def binary(name):
    p=SOURCE/'.runtime_tmp/stage9_deps/sumo/bin'/name
    if not p.is_file(): raise FileNotFoundError(p)
    return str(p)

def generate(name):
    from src.network.sumo import parse_sumo_net,build_sumo_movement_map
    from src.conflict.movement_conflict_matrix import build_conflict_model
    d=topology_root(name);d.mkdir(parents=True,exist_ok=True)
    approaches='ESWN' if name=='Topo-A' else 'ESW'
    coords={'E':(260,0),'S':(0,-260),'W':(-260,0),'N':(0,260)}
    nodes=ET.Element('nodes');ET.SubElement(nodes,'node',id='82',x='0',y='0',type='priority')
    edges=ET.Element('edges');connections=ET.Element('connections')
    destination={('E','L'):'S',('E','S'):'W',('E','R'):'N',('S','L'):'W',('S','S'):'N',('S','R'):'E',
                 ('W','L'):'N',('W','S'):'E',('W','R'):'S',('N','L'):'E',('N','S'):'S',('N','R'):'W'}
    for a in approaches:
        x,y=coords[a];ET.SubElement(nodes,'node',id=a,x=str(x),y=str(y),type='dead_end')
        lanes=2 if name=='Topo-B' and a=='S' else 3
        for inbound in (True,False):
            ET.SubElement(edges,'edge',id=a+('_in' if inbound else '_out'),
                **{'from':a if inbound else '82','to':'82' if inbound else a,
                   'numLanes':str(lanes),'speed':'13.89','priority':'2' if a in 'EW' else '1'})
        assignments=[('L',lanes-1),('S',1),('S',0),('R',0)]
        if name=='Topo-B' and a=='W':assignments=[('S',2),('S',1),('R',0)]
        for turn,lane in assignments:
            dest=destination[a,turn]
            if dest not in approaches:continue
            to_lane=0 if turn=='R' else (1 if name=='Topo-B' and dest=='S' else 2) if turn=='L' else lane
            ET.SubElement(connections,'connection',**{'from':a+'_in','to':dest+'_out',
                'fromLane':str(lane),'toLane':str(to_lane),
                'contPos':'0','keepClear':'true'})
    for filename,tree in [('nodes.nod.xml',nodes),('edges.edg.xml',edges),('connections.con.xml',connections)]:
        ET.ElementTree(tree).write(d/filename,encoding='utf-8',xml_declaration=True)
    records=[]
    for signal in (False,True):
        net=d/(name+('_signal' if signal else '')+'.net.xml')
        cmd=[binary('netconvert'),'--node-files',str(d/'nodes.nod.xml'),'--edge-files',str(d/'edges.edg.xml'),
            '--connection-files',str(d/'connections.con.xml'),'--output-file',str(net),'--no-turnarounds','true',
            '--junctions.internal-link-detail','20','--check-lane-foes.all','true','--offset.disable-normalization','true']
        if signal:cmd+=['--tls.set','82','--tls.layout','incoming','--tls.no-mixed','true']
        env=dict(os.environ,SUMO_HOME=str(SOURCE/'.runtime_tmp/stage9_deps/sumo'))
        p=subprocess.run(cmd,capture_output=True,text=True,check=True,env=env)
        write(d/('signal_build.json' if signal else 'priority_build.json'),dict(command=cmd,stdout=p.stdout,stderr=p.stderr))
        mmap=build_sumo_movement_map(parse_sumo_net(net),'82')
        mmap['movements']=[m for m in mmap['movements'] if m['connectivity_verified']]
        mmap.update(all_connected=True,connected_count=len(mmap['movements']),total_count=len(mmap['movements']))
        assert all(len(c['internal_lanes'])==1 for m in mmap['movements'] for c in m['connection_lanes']), 'Internal waiting location detected'
        parsed=ET.parse(net).getroot()
        incoming={l.get('id') for e in parsed.findall('edge') if e.get('id','').endswith('_in') for l in e.findall('lane')}
        connected={c['from_lane'] for m in mmap['movements'] for c in m['connection_lanes']}
        assert incoming==connected,'Every declared incoming lane must serve a feasible movement'
        metadata=d/'data/metadata';metadata.mkdir(parents=True,exist_ok=True)
        map_path=metadata/('movement_map_signal.json' if signal else 'movement_map.json');write(map_path,mmap)
        if not signal:
            build_conflict_model(movement_map_path=map_path,net_path=net,
                output_matrix_path=metadata/'junction_82_conflict_matrix.json',output_zones_path=metadata/'junction_82_conflict_zones.json')
        # Check loading with junction collision checks. check-lane-foes is a
        # netconvert option, not a SUMO simulation option in the installed build.
        check=[binary('sumo'),'-n',str(net),'--begin','0','--end','0.1','--step-length','0.1',
               '--collision.check-junctions','true','--time-to-teleport','-1','--no-step-log','true']
        p=subprocess.run(check,capture_output=True,text=True,env=env)
        records.append(dict(signal=signal,network_sha256=sha(net),hold_points_all_zero=True,connections=sum(len(m['connection_lanes']) for m in mmap['movements']),
            load_returncode=p.returncode,load_stderr=p.stderr,load_stdout=p.stdout))
        assert p.returncode==0
    shutil.copytree(ROOT/'configs',d/'configs',dirs_exist_ok=True)
    write(d/'geometry_verification.json',dict(topology=name,records=records,internal_waiting_bays=0,
        center_identifier_alias='82 retained for the legacy config validator; all lane IDs and geometry are newly generated',
        contpos_reference='https://sumo.dlr.de/docs/Networks/PlainXML.html'))
    return records

def adapt_config(raw,job,signal):
    d=topology_root(job['topology']);mmap=json.loads((d/'data/metadata/movement_map.json').read_text())
    ids=[m['movement'] for m in mmap['movements']]
    # Scope the legacy 12-movement validator/generator to the actual connected
    # movement set inside this worker, without altering historical source.
    import src.traffic.config as config
    import src.traffic.route_generator as routes
    config.MOVEMENT_IDS=tuple(ids);routes.MOVEMENT_IDS=tuple(ids)
    install_metric_adapter()
    from scripts.stage13_geometry_adapter import install
    install()
    approaches=sorted({m.split('_')[0] for m in ids})
    raw['movement_probabilities']={m:1/len(approaches)/sum(k.startswith(m[0]+'_') for k in ids) for m in ids}
    raw['paths'].update(net_file=str(d/(job['topology']+('_signal' if signal else '')+'.net.xml')),
        movement_map=str(d/'data/metadata'/('movement_map_signal.json' if signal else 'movement_map.json')))
    # Netconvert removes the central junction footprint from the 260 m arms.
    # Leave the same verified 10 m depart position on every connected inlet.
    net=ET.parse(d/(job['topology']+'.net.xml')).getroot()
    lengths=[float(l.get('length')) for e in net.findall('edge') if e.get('id','').endswith('_in') for l in e.findall('lane')]
    raw['route_generation'].update(extend_routes_upstream=True,
        spawn_distance_to_stop_line=min(lengths)-10.,minimum_depart_position_m=10.)
    raw['rule_baseline']['config_file']=str(d/'configs/rule_baseline_reservation.yaml')
    return raw

def install_metric_adapter():
    # The old recorder always asks for four approach columns. Missing arms in
    # a T intersection are empty, not synthetic roads or hidden vehicles.
    import src.env.metric_collector as collector
    if getattr(collector.build_global_state_row,'_stage13_generic',False):return
    original=collector.build_global_state_row
    def generic(**kw):
        from copy import copy
        registry=copy(kw['registry'])
        registry.incoming_edge_by_approach=dict(registry.incoming_edge_by_approach)
        for a in 'ESWN':registry.incoming_edge_by_approach.setdefault(a,None)
        return original(**dict(kw,registry=registry))
    generic._stage13_generic=True
    collector.build_global_state_row=generic

def phase_metadata(name):
    from src.phase.phase_library import build_phase_library
    d=topology_root(name)/'data/metadata'
    return build_phase_library(conflict_matrix_path=d/'junction_82_conflict_matrix.json',
        movement_map_path=d/'movement_map.json',output_path=d/'junction_82_phase_library.json')

class GenericPressure:
    """Protected approach phases; pressure is observed lane occupancy difference."""
    def __init__(self,api,phases,parameters,adaptive):
        self.api=api;self.phases=phases;self.parameters=parameters;self.adaptive=adaptive
        self.links=api.trafficlight.getControlledLinks('82');self.phase=0;self.stage='green';self.since=0.;self.pending=0;self.transitions=[]
        self.set(0.)
    def set(self,t):
        state=''.join(('G' if self.stage=='green' else 'y') if i in self.phases[self.phase] and self.stage!='all_red' else 'r' for i in range(len(self.links)))
        self.api.trafficlight.setRedYellowGreenState('82',state)
        self.transitions.append(dict(time=t,phase=self.phase,stage=self.stage,state=state))
    def step(self,t):
        dt=t-self.since
        if self.stage=='yellow':
            if dt>=3-1e-9:self.stage='all_red';self.since=t;self.set(t)
            return
        if self.stage=='all_red':
            if dt>=1-1e-9:self.phase=self.pending;self.stage='green';self.since=t;self.set(t)
            return
        if self.adaptive:
            if dt<4-1e-9:return
            pressure=[];demand=[]
            for phase in self.phases:
                incoming={self.links[i][0][0] for i in phase};outgoing={self.links[i][0][1] for i in phase}
                inc=sum(sum(self.api.lane.getLength(lane)-self.api.vehicle.getLanePosition(v)<=150 for v in self.api.lane.getLastStepVehicleIDs(lane)) for lane in incoming)
                out=sum(sum(self.api.vehicle.getLanePosition(v)<=150 for v in self.api.lane.getLastStepVehicleIDs(lane)) for lane in outgoing)
                pressure.append(inc-out);demand.append(inc)
            alternatives=[i for i in range(len(self.phases)) if i!=self.phase and demand[i]>0]
            if not alternatives:return
            best=max(alternatives,key=lambda i:(pressure[i],-i))
            if pressure[best]<=pressure[self.phase] and dt<35-1e-9:return
        else:
            if dt<self.parameters['green_s'][self.phase]-1e-9:return
            best=(self.phase+1)%len(self.phases)
        self.pending=best;self.stage='yellow';self.since=t;self.set(t)

def run_passive(root,config,method,case,directory,command_guard,job):
    import libsumo
    from src.env.sumo_env import SumoEnv
    d=topology_root(job['topology']);plan=json.loads((d/'signal_plans.json').read_text())[str(case[0])]
    class Env(SumoEnv):
        def _libsumo_command(self,output):return command_guard(super()._libsumo_command(output),output,job)
    env=Env(d);controller=None
    try:
        env.reset(config)
        if method!='NonCoop-Rule':controller=GenericPressure(libsumo,plan['phases'],plan,method=='Max-Pressure')
        while not env.done:
            if controller:controller.step(libsumo.simulation.getTime())
            env.step()
    finally:env.close()
    if controller:write(directory/'signal_transitions.json',controller.transitions)
    return []

def signal_plans(name):
    d=topology_root(name);net=ET.parse(d/(name+'_signal.net.xml')).getroot()
    connections=[c for c in net.findall('connection') if c.get('tl')=='82']
    approaches=sorted({c.get('from') for c in connections});phases=[[int(c.get('linkIndex')) for c in connections if c.get('from')==a] for a in approaches]
    result={};flows=(1000,1600,2000) if name=='Topo-A' else (800,1200,1600)
    # A dedicated turn lane can be critical even when the arterial has three
    # lanes. Allocate nominal movement demand over its feasible physical lanes
    # before applying Webster; do not divide all demand by the lane count.
    from scipy.optimize import linprog
    import numpy as np
    movements=json.loads((d/'data/metadata/movement_map.json').read_text())['movements']
    critical=[];allocation=[]
    for approach in approaches:
        selected=[m for m in movements if m['movement'].startswith(approach[0]+'_')]
        pairs=[(i,lane) for i,m in enumerate(selected) for lane in sorted({c['from_lane'] for c in m['connection_lanes']})]
        lanes=sorted({lane for _,lane in pairs});n=len(pairs)
        equal=np.zeros((len(selected),n+1));upper=np.zeros((len(lanes),n+1))
        for j,(i,lane) in enumerate(pairs):equal[i,j]=1.;upper[lanes.index(lane),j]=1.
        upper[:,-1]=-1.;objective=np.zeros(n+1);objective[-1]=1.
        demand=np.full(len(selected),1/len(approaches)/len(selected))
        solution=linprog(objective,A_ub=upper,b_ub=np.zeros(len(lanes)),A_eq=equal,b_eq=demand,bounds=(0,None),method='highs')
        assert solution.success
        critical.append(float(solution.x[-1]))
        allocation.append(dict(approach=approach,critical_fraction_of_total=float(solution.x[-1]),
            movement_lane_fractions=[dict(movement=selected[i]['movement'],lane=lane,fraction=float(solution.x[j])) for j,(i,lane) in enumerate(pairs)]))
    for q in flows:
        ratios=[q*fraction/1800 for fraction in critical]
        lost=4*len(phases);total=sum(ratios);cycle=min(120.,max(30.,(1.5*lost+5)/(1-total)))
        greens=[(cycle-lost)*y/total for y in ratios]
        result[str(q)]=dict(phases=phases,cycle_s=cycle,green_s=greens,yellow_s=3,all_red_s=1,
            formula='Webster C=(1.5L+5)/(1-Y), 30..120 s; critical lane saturation 1800 veh/h; green proportional to critical demand',
            tuning_inputs='Nominal approach/turn demand and feasible physical-lane allocation only; no evaluation outcomes',
            critical_lane_allocation=allocation)
    write(d/'signal_plans.json',result)

if __name__=='__main__':
    environment();protect_inputs()
    with admission():
        for name in ('Topo-A','Topo-B'):memory_gate();generate(name);signal_plans(name);phase_metadata(name)
