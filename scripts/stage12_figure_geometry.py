"""Exact trajectory headings and front-bumper vehicle geometry for Fig. 8."""
from functools import lru_cache
from pathlib import Path
import bisect
import math
import xml.etree.ElementTree as ET
import numpy as np
from shapely.geometry import LineString,Polygon,box
from shapely.ops import unary_union

ROOT=Path(__file__).resolve().parents[1]
VIEW=(-36.,-30.,36.,30.)
STOP_SPEED=.1
SOURCES={
    'front_bumper':'https://sumo.dlr.de/docs/TraCI/Vehicle_Value_Retrieval.html',
    'default_width':'https://sumo.dlr.de/docs/Definition_of_Vehicles%2C_Vehicle_Types%2C_and_Routes.html',
    'lane_geometry_scale':'https://sumo.dlr.de/doxygen/d3/dea/_r_o_lane_8h_source.html'}


@lru_cache(maxsize=1)
def network():
    root=ET.parse(ROOT/'data/sumo/chongqing_full.net.xml').getroot()
    junction=next(j for j in root.iter('junction') if j.get('id')=='82')
    xy=lambda value:np.asarray([list(map(float,p.split(',')[:2])) for p in value.split()])
    center=np.asarray([float(junction.get('x')),float(junction.get('y'))])
    shape=Polygon(xy(junction.get('shape'))-center)
    lanes={}
    for edge in root.iter('edge'):
        for lane in edge.findall('lane'):
            points=xy(lane.get('shape'));segments=np.linalg.norm(np.diff(points,axis=0),axis=1)
            lanes[lane.get('id')]=dict(id=lane.get('id'),edge=edge.get('id'),points=points,
                width=float(lane.get('width',3.2)),length=float(lane.get('length')),
                cumulative=np.r_[0.,np.cumsum(segments)])
    nearby=[l for l in lanes.values() if not l['id'].startswith(':')
            and LineString(l['points']-center).intersects(box(-70,-65,70,65))]
    pavement=unary_union([shape]+[LineString(l['points']-center).buffer(l['width']/2,cap_style=2,join_style=2)
                                for l in nearby])
    incoming={}
    for name in junction.get('incLanes').split():
        lane=lanes[name];incoming.setdefault(lane['edge'],[]).append(lane)
    assert len(incoming)==4,'Exactly four Junction 82 entry boundaries are required'
    stops=[]
    for edge,group in incoming.items():
        ends=[]
        for lane in group:
            points=lane['points']-center;direction=points[-1]-points[-2]
            direction/=np.linalg.norm(direction);normal=np.array([-direction[1],direction[0]])
            endpoint=points[-1]-.15*direction
            ends.extend((endpoint-normal*lane['width']/2,endpoint+normal*lane['width']/2))
        pair=max(((a,b) for a in ends for b in ends),key=lambda ab:np.linalg.norm(ab[0]-ab[1]))
        line=LineString(pair)
        assert pavement.buffer(.05).covers(line),edge
        assert line.hausdorff_distance(line.intersection(shape.boundary.buffer(.5)))<.5,edge
        stops.append(dict(edge=edge,points=np.asarray(pair)))
    return dict(center=center,junction=shape,lanes=lanes,nearby=nearby,pavement=pavement,stop_lines=stops)


def lane_tangent(lane,position):
    cumulative=lane['cumulative']
    geometric=float(position)*cumulative[-1]/lane['length']
    geometric=min(cumulative[-1],max(0.,geometric))
    index=min(len(cumulative)-2,max(0,bisect.bisect_right(cumulative,geometric)-1))
    direction=lane['points'][index+1]-lane['points'][index]
    norm=np.linalg.norm(direction)
    if norm<=0:raise ValueError('A zero-length lane segment has no heading')
    return direction/norm


def heading(row,track,net=None):
    net=network() if net is None else net
    now=float(row['simulation_time']);times=[float(r['simulation_time']) for r in track]
    index=bisect.bisect_left(times,now)
    if float(row['speed'])>=STOP_SPEED and 0<index<len(track)-1:
        before,after=track[index-1],track[index+1]
        direction=np.array([float(after['x'])-float(before['x']),float(after['y'])-float(before['y'])])
        if np.linalg.norm(direction)>1e-6:
            return direction/np.linalg.norm(direction),'consecutive_positions'
    lane=net['lanes'][row['lane_id']]
    return lane_tangent(lane,float(row['lane_position'])),'lane_tangent'


def in_view(row,center):
    x,y=float(row['x'])-center[0],float(row['y'])-center[1]
    return VIEW[0]<=x<=VIEW[2] and VIEW[1]<=y<=VIEW[3]


def telemetry(frame,center):
    selected=[r for r in frame if in_view(r,center)]
    stopped=sum(float(r['speed'])<STOP_SPEED for r in selected)
    return dict(moving=len(selected)-stopped,stopped=stopped,total=len(selected))


def dimensions(route):
    # The explicit route length is authoritative. SUMO's documented default
    # width is 1.8 m when a vType omits it.
    return {v.get('id'):(float(v.get('length')),float(v.get('width','1.8')))
            for v in ET.parse(route).getroot().findall('vType')}


def footprint(front,direction,length,width):
    center=np.asarray(front)-np.asarray(direction)*length/2
    normal=np.array([-direction[1],direction[0]])
    return Polygon([center+a*direction*length/2+b*normal*width/2
                    for a,b in ((1,1),(-1,1),(-1,-1),(1,-1))]),center


def draw_road(ax,net=None):
    from matplotlib.patches import Polygon as PatchPolygon
    net=network() if net is None else net
    ax.set_facecolor('#EAF0E7')
    def paint(geometry,color,z):
        parts=[geometry] if geometry.geom_type=='Polygon' else geometry.geoms
        for part in parts:
            if part.geom_type=='Polygon':ax.add_patch(PatchPolygon(np.asarray(part.exterior.coords),fc=color,ec='none',zorder=z))
    paint(net['pavement'].buffer(.35),'#64748B',1)
    paint(net['pavement'],'#D5DBE0',2)
    groups={}
    for lane in net['nearby']:groups.setdefault(lane['edge'],[]).append(lane)
    for lanes in groups.values():
        lanes=sorted(lanes,key=lambda l:int(l['id'].rsplit('_',1)[1]))
        for lane in lanes[:-1]:
            line=LineString(lane['points']-net['center']).parallel_offset(lane['width']/2,'left',join_style=2)
            for part in ([line] if line.geom_type=='LineString' else line.geoms):
                if part.geom_type=='LineString':
                    xy=np.asarray(part.coords);ax.plot(xy[:,0],xy[:,1],color='white',lw=.65,ls=(0,(4,3)),zorder=3)
    for stop in net['stop_lines']:
        xy=stop['points'];ax.plot(xy[:,0],xy[:,1],color='white',lw=1.4,solid_capstyle='butt',zorder=4)
    ax.set(xlim=(VIEW[0],VIEW[2]),ylim=(VIEW[1],VIEW[3]),aspect='equal')
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set(color='black',linewidth=.9)
    ax._map_frame=True
    ax._pavement_geometry=net['pavement']
    return net


def draw_vehicle(ax,row,track,size,net=None):
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.transforms import Affine2D
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap,Normalize
    net=network() if net is None else net
    direction,source=heading(row,track,net);length,width=size
    front=np.array([float(row['x']),float(row['y'])])-net['center']
    rectangle,center=footprint(front,direction,length,width)
    if not net['pavement'].buffer(.6).covers(rectangle):
        raise ValueError(f'Observed vehicle footprint is outside pavement: {row["vehicle_id"]}, t={row["simulation_time"]}')
    now=float(row['simulation_time'])
    history=[r for r in track if now-2.<=float(r['simulation_time'])<=now]
    if float(row['speed'])>=STOP_SPEED and len(history)>1:
        points=np.asarray([[float(r['x']),float(r['y'])] for r in history])-net['center']
        segments=np.stack((points[:-1],points[1:]),axis=1)
        cmap=LinearSegmentedColormap.from_list('motion_speed',['#91A8BD','#438F7D'])
        trail=LineCollection(segments,cmap=cmap,norm=Normalize(0,13.89),linewidths=1.3,alpha=.8,zorder=5)
        trail.set_array(np.asarray([float(r['speed']) for r in history[1:]]));ax.add_collection(trail)
    angle=math.atan2(direction[1],direction[0])
    transform=Affine2D().rotate(angle).translate(*center)+ax.transData
    color='#B91C1C' if row['vehicle_type']=='ICV' else '#334155'
    body=FancyBboxPatch((-length/2,-width/2),length,width,boxstyle='round,pad=0,rounding_size=.28',
        transform=transform,facecolor=color,edgecolor='#111827',linewidth=.4,zorder=7)
    ax.add_patch(body)
    ax.add_patch(FancyBboxPatch((length*.18,-width*.32),length*.16,width*.64,
        boxstyle='round,pad=0,rounding_size=.1',transform=transform,facecolor='#F1F5F9',
        edgecolor='none',alpha=.55,zorder=8))
    return dict(vehicle_id=row['vehicle_id'],t=now,lane_id=row['lane_id'],heading_source=source,
        heading_radians=angle,front=front.tolist(),center=center.tolist(),length=length,width=width,
        rectangle=list(map(list,rectangle.exterior.coords)),on_pavement=True)
