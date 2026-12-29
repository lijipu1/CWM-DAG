from types import SimpleNamespace as NS
from src.baselines.max_pressure_signal import MaxPressureSignal, PHASES


def controller():
    states=[]
    api=NS(trafficlight=NS(getControlledLinks=lambda _: [[(f'in{i}',f'out{i}','via')] for i in range(16)],
        setRedYellowGreenState=lambda _,state:states.append(state)),
        lane=NS(getLength=lambda _:300.),simulation=NS(getTime=lambda:0.))
    network=dict(lanes={f'{side}{i}':dict(edge=f'{side}edge{i}',index=0,length=300.)
                        for side in ('in','out') for i in range(16)},links={})
    c=MaxPressureSignal(api,network=network)
    c.pressures=lambda:([0,5,2,1],[0,5,2,1])
    return c,states


def test_clearance_intervals_and_minimum_green():
    c,s=controller()
    c.step(3.8);assert c.stage=='green'
    c.step(4.);assert c.stage=='yellow' and c.pending==1
    c.step(6.8);assert c.stage=='yellow'
    c.step(7.);assert c.stage=='all_red' and s[-1]=='r'*16
    c.step(7.8);assert c.stage=='all_red'
    c.step(8.);assert c.stage=='green' and c.phase==1


def test_ties_preserve_green_but_maximum_serves_competitor():
    c,s=controller();c.pressures=lambda:([5,5,0,0],[5,5,0,0])
    c.step(4.);assert c.stage=='green'
    c.step(35.);assert c.stage=='yellow' and c.pending==1


def test_protected_phases_match_verified_network():
    from scripts.stage11_signal import PHASES as expected, verify
    assert PHASES==expected
    assert verify()['intra_phase_conflicts']==0


def test_pressure_uses_position_zone_and_receiving_occupancy():
    c,_=controller()
    positions={'near':160.,'far':140.,'outnear1':40.,'outnear2':120.,'outfar':180.}
    c.api.lane.getLastStepVehicleIDs=lambda lane:['outnear1','outnear2','outfar'] if lane=='out3' else []
    c.api.vehicle=NS(getLanePosition=lambda vid:positions[vid],getIDList=lambda:list(positions),
        getRoute=lambda vid:['inedge3','outedge3'],getRouteIndex=lambda vid:1 if vid.startswith('out') else 0,
        getLaneID=lambda vid:'out3' if vid.startswith('out') else 'in3',getLaneIndex=lambda vid:0,
        getDrivingDistance=lambda vid,edge,pos,index:pos-positions[vid])
    del c.pressures
    p,q=c.pressures()
    assert p==[0,-1,0,0] and q==[0,1,0,0]


def test_upstream_queue_is_visible_across_short_split_edges():
    c,_=controller();del c.pressures
    # The final incoming lane is empty, but a vehicle is 45 m upstream on a
    # different split edge of the same approach. Its intended turn is read live.
    c.api.lane.getLastStepVehicleIDs=lambda lane:[]
    c.api.vehicle=NS(getIDList=lambda:['queued'],getRoute=lambda vid:['upstream','inedge3','outedge3'],
        getRouteIndex=lambda vid:0,getLaneID=lambda vid:'upstream_0',getLaneIndex=lambda vid:0,
        getDrivingDistance=lambda vid,edge,pos,index:45.,getLanePosition=lambda vid:10.)
    pressure,demand=c.pressures()
    assert pressure==[0,1,0,0] and demand==[0,1,0,0]
    c.step(4.);assert c.pending==1 and c.stage=='yellow'


def test_receiving_detector_traverses_splits_without_duplicate_lanes():
    from src.baselines.max_pressure_signal import receiving_corridor
    network=dict(lanes={k:dict(edge=e,length=n) for k,e,n in
        [('exit','exit_edge',5.),('via',':split',.5),('after','same_road',100.),('far','same_road_2',100.)]},
        links={'exit':[('via','after')],'via':[('after','after')],'after':[('far','far')]})
    assert receiving_corridor('exit',network,150.)=={'exit':0.,'via':5.,'after':5.5,'far':105.5}
