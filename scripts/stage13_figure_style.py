"""Print-scale typography and explicit geometric layout auditing."""
from pathlib import Path
import os,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
QA=ROOT/'outputs/stage13_trc/figure_qa';QA.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(QA/'mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.markers import MarkerStyle
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from shapely.geometry import box,Point,LineString,Polygon
for p in (ROOT.parent/'cp-dag-reciprocal-llm-20261125/outputs/stage12_trc_final/fonts').glob('*.TTF'):font_manager.fontManager.addfont(str(p))
plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'pdf.fonttype':42,'ps.fonttype':42,
 'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black','xtick.color':'black','ytick.color':'black',
 'axes.unicode_minus':False,'axes.labelsize':13,'axes.titlesize':13,'axes.titleweight':'bold',
 'xtick.labelsize':11,'ytick.labelsize':11,'legend.fontsize':11,'figure.facecolor':'white','savefig.facecolor':'white',
 'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic',
 'mathtext.bf':'Times New Roman:bold','mathtext.sf':'Times New Roman','mathtext.tt':'Times New Roman',
 'mathtext.cal':'Times New Roman:italic','mathtext.fallback':None})

def style(ax):
 ax._quantitative=True
 ax.margins(y=max(.10,ax.margins()[1]))
 ax.tick_params(which='both',direction='in',top=True,right=True,pad=6,length=3.5)
 for spine in ax.spines.values():spine.set(color='black',linewidth=.9)
 ax.grid(color='#E2E8F0',ls='--',lw=.5,axis='y');ax.set_axisbelow(True)

def heading(ax,title):ax.set_title(title,loc='left',pad=14)

def visible_text(fig):
 renderer=fig.canvas.get_renderer();out=[]
 for t in fig.findobj(Text):
  if not t.get_visible() or not t.get_text().strip():continue
  hidden=False
  for ax in fig.axes:
   for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
    if not axis.get_visible() and t in [axis.label,axis.offsetText,*[z for tick in axis.get_major_ticks()+axis.get_minor_ticks() for z in (tick.label1,tick.label2)]]:hidden=True
    for tick in axis.get_major_ticks()+axis.get_minor_ticks():
     if t in (tick.label1,tick.label2) and not min(lim)<=tick.get_loc()<=max(lim):hidden=True
  if hidden:continue
  bb=t.get_window_extent(renderer)
  if bb.width and bb.height:out.append((t,box(bb.x0,bb.y0,bb.x1,bb.y1)))
 return out

def audit(fig,n):
 fig.set_dpi(300);fig.canvas.draw();texts=visible_text(fig);errors=[];collisions=[];obstacles=[];clearances={}
 legends=list(fig.legends)+[ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
 legend_texts={id(t) for legend in legends for t in legend.get_texts()}
 for ax in fig.axes:
  for vertices in getattr(ax,'_audit_vehicle_polygons',[]):
   obstacles.append(('vehicle footprint',Polygon(ax.transData.transform(vertices))))
  framed=getattr(ax,'_quantitative',False) or getattr(ax,'_map_frame',False)
  if framed:
   for name,spine in ax.spines.items():
    if not spine.get_visible() or abs(spine.get_linewidth()-.9)>1e-8:
     errors.append(['frame style',name])
  if getattr(ax,'_quantitative',False):
   for axis in (ax.xaxis,ax.yaxis):
    if axis._major_tick_kw.get('tickdir')!='in' or not axis._major_tick_kw.get('tick2On'):
     errors.append(['tick style',axis.axis_name])
  for name,sp in ax.spines.items():
   if framed and sp.get_visible():
    verts=sp.get_transform().transform(sp.get_path().vertices)
    if len(verts)>1:obstacles.append(('spine',LineString(verts).buffer(sp.get_linewidth()*300/144)))
  for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
   for tick in axis.get_major_ticks()+axis.get_minor_ticks():
    if not getattr(ax,'_quantitative',False):continue
    if not min(lim)<=tick.get_loc()<=max(lim):continue
    for mark in (tick.tick1line,tick.tick2line):
     if mark.get_visible():
      bb=mark.get_window_extent(fig.canvas.get_renderer());obstacles.append(('inward tick',box(*bb.extents)))
  for line_ in getattr(ax,'_audit_leaders',[]):
   points=line_.get_transform().transform(line_.get_xydata());obstacles.append(('leader',LineString(points).buffer(line_.get_linewidth()*300/144)))
  for xy,radius in getattr(ax,'_audit_markers',[]):
   pixel=ax.transData.transform(xy);obstacles.append(('scatter marker',Point(pixel).buffer(radius*300/72)))
  if getattr(ax,'_quantitative',False):
   for artist in ax.lines:
    marker=artist.get_marker()
    if marker in (None,'None','',' '):continue
    shape=MarkerStyle(marker);verts=shape.get_path().transformed(shape.get_transform()).vertices
    radius=(float(np.linalg.norm(verts,axis=1).max())*artist.get_markersize()+.5*(artist.get_markeredgewidth() or 0))*300/72
    for xy in artist.get_xydata():
     if np.isfinite(xy).all() and min(ax.get_xlim())<=xy[0]<=max(ax.get_xlim()) and min(ax.get_ylim())<=xy[1]<=max(ax.get_ylim()):
      obstacles.append(('line marker',Point(ax.transData.transform(xy)).buffer(radius)))
   for artist in ax.collections:
    if not isinstance(artist,PathCollection):continue
    offsets=artist.get_offsets();sizes=artist.get_sizes();paths=artist.get_paths();widths=artist.get_linewidths()
    for j,xy in enumerate(offsets):
     if np.isfinite(xy).all():
      extent=float(np.linalg.norm(paths[j%len(paths)].vertices,axis=1).max()) if paths else .5
      stroke=widths[j%len(widths)]/2 if len(widths) else 0.
      radius=(np.sqrt(sizes[j%len(sizes)])*extent+stroke)*300/72 if len(sizes) else 3.
      obstacles.append(('scatter marker',Point(artist.get_offset_transform().transform(xy)).buffer(radius)))
 for legend in legends:
  bb=legend.get_window_extent(fig.canvas.get_renderer());obstacles.append(('legend',box(*bb.extents)))
 for kind,marker in obstacles:
  if kind not in ('line marker','scatter marker'):continue
  for boundary,geometry in obstacles:
   if boundary not in ('spine','inward tick','legend'):continue
   distance=marker.distance(geometry);key=kind+' to '+boundary
   clearances[key]=min(clearances.get(key,float('inf')),distance)
   if distance<1e-9:errors.append([key,distance])
 for i,(t,b) in enumerate(texts):
  if not box(0,0,fig.bbox.width,fig.bbox.height).covers(b):errors.append(['overflow',t.get_text()])
  if to_hex(t.get_color())!='#000000':errors.append(['nonblack',t.get_text()])
  if t.get_alpha() not in (None,1.) or matplotlib.colors.to_rgba(t.get_color())[3]!=1.:
   errors.append(['nonopaque text',t.get_text()])
  if t.get_fontsize()<10.5:errors.append(['small font',t.get_text(),t.get_fontsize()])
  if t.get_fontproperties().get_name()!='Times New Roman':errors.append(['font',t.get_text()])
  for u,c in texts[i+1:]:
   if b.intersection(c).area>1e-9:collisions.append([t.get_text(),u.get_text()])
  if n in range(1,16) or getattr(t,'_strict_clearance',False):
   for kind,g in obstacles:
    # A legend necessarily contains its own labels. Its labels still have to
    # clear plotted markers, leaders, spines and ticks outside that legend.
    if kind=='legend' and id(t) in legend_texts:continue
    distance=b.distance(g);clearances[kind]=min(clearances.get(kind,float('inf')),distance)
    if distance<1e-9:errors.append([kind,t.get_text(),distance])
 for t,b in texts:
  if any(s in t.get_text().lower() for s in ('h-cpdag','gpu','cuda','vmap')):errors.append(['forbidden terminology',t.get_text()])
 from collections import Counter
 return dict(figsize=list(fig.get_size_inches()),text_count=len(texts),text_collisions=collisions,errors=errors,
  audit_dpi=300,minimum_font_pt=min(t.get_fontsize() for t,_ in texts),
  obstacle_counts=dict(Counter(kind for kind,_ in obstacles)),minimum_text_clearance_px=clearances)
