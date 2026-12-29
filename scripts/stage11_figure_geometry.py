"""Cartographic helpers using the unchanged SUMO geometry."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from matplotlib.patches import Polygon,Circle,Rectangle,FancyBboxPatch
from matplotlib.transforms import Affine2D
from matplotlib.colors import LinearSegmentedColormap
ROOT=Path(__file__).resolve().parents[1]
NETWORK=None
SPEEDMAP=LinearSegmentedColormap.from_list('icv_speed',['#38BDF8','#06B6D4','#10B981'])
def track(path):return Path(path)
def network():
 root=ET.parse(track(ROOT/'data/sumo/chongqing_full.net.xml')).getroot();j=next(j for j in root.iter('junction') if j.get('id')=='82')
 xy=lambda s:np.array([list(map(float,t.split(','))) for t in s.split()]);center=np.array([float(j.get('x')),float(j.get('y'))]);lanes=[]
 for e in root.iter('edge'):
  for l in e.findall('lane'):
   q=xy(l.get('shape'))
   if np.any(np.linalg.norm(q-center,axis=1)<160):lanes.append(dict(id=l.get('id'),edge=e.get('id'),points=q,width=float(l.get('width',3.2))))
 return center,xy(j.get('shape')),lanes,j.get('incLanes').split()

def net():
 global NETWORK
 if NETWORK is None:NETWORK=network()
 return NETWORK

def body(v):
 theta=np.deg2rad(v['angle']);d=np.array([np.sin(theta),np.cos(theta)]);return np.array([v['x'],v['y']])-d*v['length']/2

def road(ax,mini=False):
 """SUMO pavement and connectors; decorative furniture is illustrative."""
 from shapely.geometry import LineString,Polygon as SP,MultiPoint,box as SB
 from shapely.ops import unary_union
 center,poly,lanes,incoming=net();external=[l for l in lanes if not l['id'].startswith(':')]
 pavement=unary_union([LineString(l['points']-center).buffer(l['width']/2,cap_style=2,join_style=2) for l in external]+[SP(poly-center)])
 def paint(g,fc,ec='none',lw=.5,z=1):
  for p in [g] if g.geom_type=='Polygon' else g.geoms:
   if p.geom_type=='Polygon':ax.add_patch(Polygon(np.asarray(p.exterior.coords),fc=fc,ec=ec,lw=lw,zorder=z))
 ax.set_facecolor('#F8FAFC');garden=SB(-60,-50,60,50).difference(pavement.buffer(2.6))
 ax._pavement_geometry=pavement
 ax._grass_geometry=garden
 paint(garden,'#D8EAD3','#A8C9A0',.6,.5);paint(pavement.buffer(2.6),'#E5E7EB','#1E293B',.6,1);paint(pavement,'#47525E','#1E293B',.7,2)
 ax._uniform_pavement=True
 # Single asphalt geometry, including the junction. No contrasting central patch.
 for l in lanes:
  q=l['points']-center
  if l['id'].startswith(':82_'):ax.plot(q[:,0],q[:,1],c='white',lw=.65,ls=(0,(4,4)),alpha=.22,zorder=3)
 groups={}
 for l in external:groups.setdefault(l['edge'],[]).append(l)
 for ls in groups.values():
  ls=sorted(ls,key=lambda l:int(l['id'].rsplit('_',1)[1]))
  for l in ls[:-1]:
   g=LineString(l['points']-center).parallel_offset(l['width']/2,'left',join_style=2)
   if g.geom_type=='LineString':q=np.asarray(g.coords);ax.plot(q[:,0],q[:,1],c='white',lw=.6,ls=(0,(5,5)),alpha=.9,zorder=4)
  if not any(l['id'] in incoming for l in ls):continue
  med=LineString(ls[-1]['points']-center).parallel_offset(ls[-1]['width']/2,'left',join_style=2)
  for side in ['left','right']:
   g=med.parallel_offset(.16,side,join_style=2)
   if g.geom_type=='LineString':q=np.asarray(g.coords);ax.plot(q[:,0],q[:,1],c='#FACC15',lw=.45 if mini else .9,zorder=4)
  for l in ls:
   q=l['points']-center;end=q[-1];d=q[-1]-q[-2];d/=np.linalg.norm(d);normal=np.array([-d[1],d[0]]);stop=end-d*.55
   q=np.array([stop-normal*l['width']*.45,stop+normal*l['width']*.45]);ax.plot(q[:,0],q[:,1],c='white',lw=.7 if mini else 1.9,zorder=5)
   for off in np.arange(-l['width']/2+.25,l['width']/2,.85):
    c=end-d*4+normal*off;ax.add_patch(Polygon([c+d*a+normal*b for a,b in [(-1.4,-.22),(1.4,-.22),(1.4,.22),(-1.4,.22)]],fc='white',ec='none',zorder=5))
   p=end-d*13;ax.annotate('',xy=p+d*2,xytext=p-d*2,arrowprops=dict(arrowstyle='->',color='white',lw=.7),zorder=5)
 ax.set(xlim=(-44,44),ylim=(-36,36),aspect='equal');ax.set_xticks([]);ax.set_yticks([])
 for sp in ax.spines.values():sp.set(visible=True,color='black',lw=.95)
 return center

def vehicle(ax,v,center):
 p=body(v)-center;stop=v['speed']<.5;c='#DC2626' if stop else ('#F59E0B' if not v['is_icv'] else '#10B981')
 if stop:ax.add_patch(Circle(p,2.8,fc='#DC2626',ec='none',alpha=.19,zorder=6))
 tr=Affine2D().rotate_deg(-v['angle']).translate(*p)+ax.transData;w=v.get('width',1.8);l=v['length']
 patch=FancyBboxPatch((-w/2,-l/2),w,l,boxstyle='round,pad=0,rounding_size=.28',transform=tr,fc=c,ec='#0F172A',lw=.65,zorder=8)
 ax.add_patch(patch)
 if not hasattr(ax,'_vehicle_patches'):ax._vehicle_patches=[]
 ax._vehicle_patches.append(patch)
 for yy in [.15,-.30]:ax.add_patch(Rectangle((-w*.36,l*yy),w*.72,l*.15,fc='#1F3A60',ec='#BFDBFE',lw=.25,transform=tr,zorder=9))
 if stop and not v['is_icv']:ax.add_patch(Rectangle((-w*.25,-l*.04),w*.5,l*.12,fc='#F59E0B',ec='none',transform=tr,zorder=10))
