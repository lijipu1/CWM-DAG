#!/usr/bin/env python3
"""Stage 11 figures. All empirical panels require the complete frozen M2 record."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,os,sys,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
protect_worker();wait_for_memory()
QA=ROOT/'stage11_evidence/figures_v7';QA.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(QA/'mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Patch
from matplotlib.text import Text
from matplotlib.markers import MarkerStyle
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from shapely.geometry import box,Point,LineString,Polygon as ShapePolygon
from scripts.stage11_m2_metrics import SOTA,ABLATIONS,folder
from scripts.stage11_figure_geometry import road,vehicle,net
OUT=ROOT/'paper_trc/figures'
BRAIN=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1')
E=ROOT/'stage11_evidence'
NAMES=['fig1_framework_overview','fig2_module_dual_conformal_wm','fig3_module_cpdag_nrce','fig4_module_cteureka_crn','fig5_regime_phase_diagram','fig6_sota_penetration_curves','fig7_safety_and_rolling_interweaving','fig8_qualitative_control_showcase','fig9_spacetime_passby_trajectories','fig10_rl_training_and_llm_evolution','fig11_hdv_externality_and_tail_cdf','fig12_ablation_study','fig13_computational_latency']
FLOWS=[800,1200,1600,2000,2400,2800];PENS=[.1,.2,.4,.6,.8,1.]
COLORS=['#374151','#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9','#6A3D9A','#B15928','#999999','#D55E00','#C71929']
C=dict(zip(SOTA,COLORS));MARK=dict(zip(SOTA,['s','D','v','^','>','d','X','P','<','h','o']))
INPUTS={};AUDIT={};PAYLOAD={};NOTES=[];DATA=None;M1=None;NO_EXPORT=False
for p in (ROOT/'outputs/stage11_trc_peak/fonts').glob('*.TTF'):font_manager.fontManager.addfont(str(p))
assert font_manager.FontProperties(fname=str(ROOT/'outputs/stage11_trc_peak/fonts/Times.TTF')).get_name()=='Times New Roman'
plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'pdf.fonttype':42,'ps.fonttype':42,'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black','xtick.color':'black','ytick.color':'black','axes.unicode_minus':False,'axes.labelsize':12,'axes.titlesize':12,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
plt.rcParams.update({'mathtext.fontset':'custom','mathtext.rm':'Times New Roman',
                     'mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold',
                     'mathtext.sf':'Times New Roman','mathtext.tt':'Times New Roman',
                     'mathtext.cal':'Times New Roman:italic','mathtext.fallback':None})
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def read(p):
 p=Path(p);INPUTS[str(p.relative_to(ROOT))]=sha(p);return json.loads(p.read_text())
def load():
 global DATA,M1
 DATA=read(E/'trc_stage11_master_results.json');M1=read(E/'m1_summary.json')
 assert DATA['complete'] and M1['complete'] and len(M1['scenarios'])==324
 assert read(E/'stage11_m2_integrity.json')['passed']
 for p in (ROOT/'outputs/stage11_trc_peak/fonts').glob('*.TTF'):INPUTS[str(p.relative_to(ROOT))]=sha(p)
 for name in ('stage11_figure_geometry.py','stage11_schematics.py','stage11_showcase_telemetry.py'):
  helper=ROOT/'scripts'/name;INPUTS[str(helper.relative_to(ROOT))]=sha(helper)
 for name in ('data/sumo/chongqing_full.net.xml','data/sumo/chongqing_full_signal82.net.xml',
              'data/metadata/movement_map.json','data/metadata/junction_82_conflict_matrix.json',
              'src/network/runtime_geometry.py','src/control/conflict_gap_controller.py',
              'scripts/stage10_metrics.py','scripts/stage11_m2_metrics.py','scripts/verify_trc_figures_v7.py'):
  INPUTS[name]=sha(ROOT/name)
def records(m,q=None,p=None):return [r for r in DATA['scenarios'][m] if (q is None or r['case'][0]==q) and (p is None or r['case'][1]==p)]
def mean(rs,k,g='ICV'):
 n=sum(r['groups'][g]['n'] for r in rs)
 return sum(r['groups'][g][k+'_sum'] for r in rs)/n if n else np.nan

def rate(rs):
 n=sum(r['rolling_denominator'] for r in rs)
 return 100*sum(r['rolling_count'] for r in rs)/n if n else np.nan

def label(m):return 'Ours (H-CPDAG)' if m=='Ours' else m

def style(ax):
 ax._quantitative=True
 ax.tick_params(which='both',direction='in',top=True,right=True,pad=6,length=4)
 ax.tick_params(which='minor',length=2)
 for s in ax.spines.values():s.set(color='black',linewidth=1)
 ax.grid(color='#dddddd',ls=':',lw=.5,axis='y');ax.set_axisbelow(True)

def heading(ax,s):ax.set_title(s,loc='left',pad=14)
def legends(fig,methods=SOTA,y=.995,ncol=6,extra=None):
 return fig.legend(handles=[Line2D([],[],color=C[m],marker=MARK[m],lw=1.6,label=label(m)) for m in methods]+(extra or []),loc='upper center',bbox_to_anchor=(.5,y),ncol=ncol,frameon=False,columnspacing=1.3,handlelength=1.8)
def line(ax,m,x,y):return ax.plot(x,y,color=C[m],marker=MARK[m],lw=2 if m=='Ours' else 1.2,ms=4,label=label(m))
def txt(ax,x,y,s,size=11,**kw):return ax.text(x,y,s,ha=kw.pop('ha','center'),va=kw.pop('va','center'),fontsize=size,color='black',**kw)
def card(ax,x,y,w,h,title,body,fill='#eef3f7'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01',facecolor=fill,edgecolor='black',lw=1))
 txt(ax,x+w/2,y+h-.22,title,12,fontweight='bold');txt(ax,x+w/2,y+(h-.35)/2,body,11,linespacing=1.5)
def arrow(ax,a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,color='black',lw=1.1))
def canvas(w,h):
 f=plt.figure(figsize=(w,h));a=f.add_axes([0,0,1,1]);a.set(xlim=(0,w),ylim=(0,h));a.axis('off');return f,a

def visible_text(fig):
 renderer=fig.canvas.get_renderer();out=[]
 for t in fig.findobj(Text):
  if not t.get_visible() or not t.get_text().strip():continue
  hidden=False
  for ax in fig.axes:
   for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
    for tick in axis.get_major_ticks()+axis.get_minor_ticks():
     if t in (tick.label1,tick.label2) and not min(lim)<=tick.get_loc()<=max(lim):hidden=True
  if hidden:continue
  bb=t.get_window_extent(renderer)
  if bb.width and bb.height:out.append((t,box(bb.x0,bb.y0,bb.x1,bb.y1)))
 return out

def uniform_asphalt_panels(fig):
 count=0
 for ax in fig.axes:
  if not hasattr(ax,'_pavement_geometry'):continue
  pavement=[p for p in ax.patches if p.get_zorder()==2]
  count+=bool(pavement) and all(to_hex(p.get_facecolor())=='#47525e' and p.get_facecolor()[3]==1 for p in pavement)
 return count

def audit(fig,n):
 fig.set_dpi(300);fig.canvas.draw();texts=visible_text(fig);errors=[];collisions=[];obstacles=[];clearances={}
 legend_texts={id(t) for legend in fig.legends for t in legend.get_texts()}
 for ax in fig.axes:
  for name,sp in ax.spines.items():
   if getattr(ax,'_quantitative',False) and sp.get_visible():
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
 for legend in fig.legends:
  bb=legend.get_window_extent(fig.canvas.get_renderer());obstacles.append(('legend',box(*bb.extents)))
 for i,(t,b) in enumerate(texts):
  if not box(0,0,fig.bbox.width,fig.bbox.height).covers(b):errors.append(['overflow',t.get_text()])
  if to_hex(t.get_color())!='#000000':errors.append(['nonblack',t.get_text()])
  if t.get_alpha() not in (None,1.) or matplotlib.colors.to_rgba(t.get_color())[3]!=1.:
   errors.append(['nonopaque text',t.get_text()])
  if t.get_fontsize()<10.5:errors.append(['small font',t.get_text(),t.get_fontsize()])
  if t.get_fontproperties().get_name()!='Times New Roman':errors.append(['font',t.get_text()])
  for u,c in texts[i+1:]:
   if b.intersection(c).area>1e-9:collisions.append([t.get_text(),u.get_text()])
  if n in range(1,14) or getattr(t,'_strict_clearance',False):
   for kind,g in obstacles:
    # A legend necessarily contains its own labels. Its labels still have to
    # clear plotted markers, leaders, spines and ticks outside that legend.
    if kind=='legend' and id(t) in legend_texts:continue
    distance=b.distance(g);clearances[kind]=min(clearances.get(kind,float('inf')),distance)
    if distance<6:errors.append([kind,t.get_text(),distance])
 grass=[]
 for ax in fig.axes:
  for t in getattr(ax,'_grass_callouts',[]):
   bb=t.get_bbox_patch().get_window_extent(fig.canvas.get_renderer());pts=ax.transData.inverted().transform([[bb.x0,bb.y0],[bb.x1,bb.y1]])
   passed=ax._grass_geometry.covers(box(*pts.ravel()));grass.append(passed)
   if not passed:errors.append(['callout outside grass',t.get_text()])
   for patch in getattr(ax,'_vehicle_patches',[]):
    from shapely.geometry import Polygon
    shape=Polygon(patch.get_transform().transform(patch.get_path().vertices))
    if shape.intersects(box(*bb.extents)):errors.append(['callout obscures vehicle',t.get_text()])
 extra={}
 if n==8:
  leg=fig.legends[0].get_window_extent(fig.canvas.get_renderer());headers=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.texts if getattr(t,'_time_header',False)]
  extra['legend_header_gap_px']=min(leg.y0-h.y1 for h in headers)
  if extra['legend_header_gap_px']<40:errors.append(['legend header gap',extra])
  extra['uniform_asphalt_panels']=uniform_asphalt_panels(fig)
  if extra['uniform_asphalt_panels']!=12:errors.append(['nonuniform asphalt',extra['uniform_asphalt_panels']])
 if n in range(1,14):
  for t,b in texts:
   if any(s in t.get_text().lower() for s in ('gpu','cuda','vmap')):errors.append(['forbidden terminology',t.get_text()])
 from collections import Counter
 return dict(figsize=list(fig.get_size_inches()),text_count=len(texts),text_collisions=collisions,errors=errors,grass_callouts=grass,
             audit_dpi=300,minimum_font_pt=min(t.get_fontsize() for t,_ in texts),
             obstacle_counts=dict(Counter(kind for kind,_ in obstacles)),minimum_text_clearance_px=clearances,**extra)

def save(fig,n):
 name=NAMES[n-1];AUDIT[name]=audit(fig,n)
 if not NO_EXPORT:
  OUT.mkdir(parents=True,exist_ok=True)
  if OUT==ROOT/'paper_trc/figures':
   archive=QA/'pre_v7_archive';archive.mkdir(exist_ok=True)
   for ext in ('pdf','png'):
    previous=OUT/(name+'.'+ext);backup=archive/previous.name
    if previous.exists() and not backup.exists():
     shutil.copy2(previous,backup);assert sha(previous)==sha(backup)
  fig.savefig(OUT/(name+'.pdf'),metadata={'Creator':'Stage 11 verified figure pipeline'})
  fig.savefig(OUT/(name+'.png'),dpi=300)
 plt.close(fig)

def fig1():
 from scripts.stage11_schematics import render
 render(sys.modules[__name__],1)

def fig2():
 from scripts.stage11_schematics import render
 render(sys.modules[__name__],2)

def fig3():
 from scripts.stage11_schematics import render
 render(sys.modules[__name__],3)

def fig4():
 from scripts.stage11_schematics import render
 render(sys.modules[__name__],4)

def fig5():
 f=plt.figure(figsize=(13.6,7.0));a=f.add_axes([.08,.18,.46,.63]);b=f.add_axes([.67,.18,.30,.63]);vals=[];incomplete=[]
 for q in FLOWS:
  row=[]
  for p in PENS:
   cell=M1['tables'][str(q)][str(p)]
   row.append(cell['Signal-Control']['All']['waiting_time']-cell['Ours']['All']['waiting_time'])
   incomplete.append(any(cell[m]['completion_pct']<100 for m in ('Ours','Signal-Control')))
  vals.append(row)
 shown=np.where(np.array(incomplete).reshape(6,6),np.nan,np.array(vals));vmax=np.nanmax(abs(shown))
 cmap=matplotlib.colors.LinearSegmentedColormap.from_list('waiting_gain',['#e7aaaa','#ffffff','#a8cce6'])
 a.pcolormesh(np.arange(7)-.5,np.arange(7)-.5,np.ma.masked_invalid(shown),cmap=cmap,vmin=-vmax,vmax=vmax,shading='flat')
 a.set(xlim=(-.5,5.5),ylim=(-.5,5.5))
 for i,q in enumerate(FLOWS):
  pstar=M1['crossovers']['by_flow'][str(q)]['p_star_by_metric']['All_waiting_time']
  for j,p in enumerate(PENS):
   bad=incomplete[6*i+j]
   if bad:a.add_patch(plt.Rectangle((j-.5,i-.5),1,1,fc='#dddddd',ec='#aaaaaa',hatch='///'))
   zone='I' if q<=M1['crossovers']['Q_crit_grid'] else 'III' if pstar is not None and p>=pstar else 'II'
   cell_label='incomplete' if bad else f'{vals[i][j]:.2f}\n{zone}'
   if not bad and p==1. and M1['crossovers']['by_flow'][str(q)]['p_star_joint'] is None:cell_label+='\n(no joint)'
   txt(a,j,i,cell_label,10.5)
 boundaries={}
 for key,ls,color,width in [('waiting','-','black',2.6),('joint','--','#47525E',1.8)]:
  boundary=[]
  for q in FLOWS:
   row=M1['crossovers']['by_flow'][str(q)]
   p=row['p_star_by_metric']['All_waiting_time'] if key=='waiting' else row['p_star_joint']
   boundary.append(PENS.index(p)-.5 if p in PENS else 5.5)
  # Shared segments remain visible as a dashed overlay on the thicker primary boundary.
  for i,x in enumerate(boundary):a.plot([x,x],[i-.5,i+.5],c=color,ls=ls,lw=width,clip_on=False)
  for i in range(5):a.plot([boundary[i],boundary[i+1]],[i+.5,i+.5],c=color,ls=ls,lw=width)
  boundaries[key]=boundary
 qcrit=M1['crossovers']['Q_crit_grid'];a.axhline(FLOWS.index(qcrit)+.5,c='black',ls='--',lw=1.2)
 a.set(xticks=range(6),xticklabels=[10,20,40,60,80,100],yticks=range(6),yticklabels=FLOWS,xlabel='ICV penetration (%)',ylabel='Demand (veh/h)')
 heading(a,'(a) All-vehicle waiting gain: Signal − Ours (s)');style(a);a.grid(False)
 qs=FLOWS+[3000];scale={}
 for m in ('NonCoop-Rule','Signal-Control','Ours'):
  y=[M1['tables'][str(q)]['1.0'][m]['All']['waiting_time'] for q in qs];line(b,m,qs,y);scale[m]=y
 b.set(xlabel='Demand (veh/h)',ylabel='All-vehicle waiting time (s)',xticks=[800,1200,1600,2000,2400,2800,3000]);b.tick_params(axis='x',rotation=45)
 style(b);heading(b,'(b) Demand scaling at p = 100%')
 handles=[Line2D([],[],color=C[m],marker=MARK[m],lw=1.6,label=label(m)) for m in ('NonCoop-Rule','Signal-Control','Ours')]
 handles.extend([Line2D([],[],color='black',lw=2.6,label=r'Waiting boundary $p^*_W$'),Line2D([],[],color='#47525E',ls='--',lw=1.8,label=r'Strict joint $p^*_{joint}$'),Line2D([],[],color='black',ls='--',lw=1.2,label=r'$Q_{crit}=2000$ veh/h')])
 f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.99),ncol=3,frameon=False)
 f.text(.08,.055,'I  All-p advantage     II  Low-p signal retention     III  Peak-p waiting crossover',fontsize=11)
 NOTES.append('Fig5: this is a categorical grid. Step boundaries and the Qcrit guide are drawn on cell interfaces to separate tested regimes, not interpolated numeric thresholds. Waiting advantages use full generated populations. Grey cells have incomplete outcomes. Qcrit=2000 on the tested grid. The 3000 veh/h check uses only seed 42; no merge saturation was established. No continuous threshold interpolation.')
 PAYLOAD['fig5']={'gain':vals,'incomplete':incomplete,'boundaries':boundaries,'scaling_flows':qs,'scaling_penetration':1.,'scaling':scale,'p_star_waiting':[M1['crossovers']['by_flow'][str(q)]['p_star_by_metric']['All_waiting_time'] for q in FLOWS],'p_star_joint':[M1['crossovers']['by_flow'][str(q)]['p_star_joint'] for q in FLOWS],'Q_crit_grid':qcrit};save(f,5)

def fig6():
 f,axs=plt.subplots(2,4,figsize=(13.6,7.4));f.subplots_adjust(left=.065,right=.985,bottom=.1,top=.82,wspace=.34,hspace=.36)
 shown=(800,1600,2000,2800 if records('Ours',2800) else 2400);PAYLOAD['fig6/flows']=shown
 NOTES.append('Fig6: focused y scale is linear through 10s and logarithmic above, with linscale 1.2. All selected cell means remain plotted, including extreme baseline means; means use the full generated population. At 2800 veh/h only p=100% belongs to the primary waiting-dominance domain.')
 PAYLOAD['fig6/y_scale']={'type':'symlog','linthresh':10,'linscale':1.2}
 for j,q in enumerate(shown):
  for i,k in enumerate(('waiting_time','time_loss')):
   a=axs[i,j]
   for m in SOTA:
    ps=[p for p in PENS if records(m,q,p)];ys=[mean(records(m,q,p),k) for p in ps];line(a,m,100*np.array(ps),ys)
    PAYLOAD[f'fig6/{q}/{k}/{m}']={'p':ps,'values':ys}
   from matplotlib.ticker import FuncFormatter
   a.set_yscale('symlog',linthresh=10,linscale=1.2);upper=a.get_ylim()[1];a.set_ylim(-.4,upper)
   a.set_yticks([v for v in (0,2,5,10,30,100,300) if v<=upper]);a.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:g}'))
   style(a);a.set_xticks([20,60,100]);a.set_xlabel('Penetration (%)')
   if j==0:a.set_ylabel('ICV '+k.replace('_',' ')+' (s)')
   if i==0:heading(a,f'{q} veh/h')
 legends(f);data_note(f,.065,.025,'Only cells in the frozen signal-free viable domain are shown; incomplete baseline delays are censored lower bounds.',fontsize=10.5);save(f,6)

def focused_x(ax,knee,upper,lower=0.,fraction=.40):
 from matplotlib.ticker import FixedLocator,FuncFormatter
 shoulder=min(20.,upper*.999);middle_fraction=.45;tail_fraction=1-fraction-middle_fraction
 span=knee-lower;middle_log=np.log(shoulder/knee);tail_log=np.log(upper/shoulder)
 def forward(x):
  x=np.asarray(x,float)
  return np.where(x<=knee,(x-lower)/span*fraction,
   np.where(x<=shoulder,fraction+middle_fraction*np.log(np.maximum(x,knee)/knee)/middle_log,
    fraction+middle_fraction+tail_fraction*np.log(np.maximum(x,shoulder)/shoulder)/tail_log))
 def inverse(y):
  y=np.asarray(y,float)
  return np.where(y<=fraction,lower+y/fraction*span,
   np.where(y<=fraction+middle_fraction,knee*np.exp((y-fraction)/middle_fraction*middle_log),
    shoulder*np.exp((y-fraction-middle_fraction)/tail_fraction*tail_log)))
 ax.set_xscale('function',functions=(forward,inverse));ax.set_xlim(lower,upper)
 ticks=[v for v in (7,9,12,16,20,100) if lower<=v<=upper]
 ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))


def fig7():
 NOTES.append('Fig7 frontier x-axis allocates 40% to the linear range through 10s, 45% to log(10–20s), and 15% to log(20s–maximum); marker coordinates are observed costs. Zero-collision badge refers to ICV-involved collisions, while the y-axis counts critical conflicts.')
 f=plt.figure(figsize=(13.6,8.4));a=f.add_axes([.075,.52,.365,.305]);b=f.add_axes([.595,.52,.155,.305]);c=f.add_axes([.81,.52,.16,.305]);rs={m:records(m) for m in SOTA}
 legends(f,SOTA,y=.988,ncol=6)
 xs=[mean(rs[m],'time_loss') for m in SOTA];ys=[sum(r['critical_conflicts'] for r in rs[m]) for m in SOTA]
 a.set(xlim=(-max(xs)*.03,max(xs)*1.25+1),ylim=(-32,max(ys)*1.16+1),xlabel='Mean ICV time loss (s)',ylabel='Critical conflicts (count)');style(a);heading(a,'(a) Efficiency–safety frontier')
 focused_x(a,knee=10.,upper=max(12.,max(xs)*1.25),lower=max(0.,min(xs)-1.2))
 a._audit_markers=[];a._audit_leaders=[]
 offsets={'NonCoop-Rule':(10,-2,'left'),'Signal-Control':(10,10,'left'),'VTL-Phase':(-10,-2,'right'),
          'FCFS-AIM':(-10,-12,'right'),'VP-DFST':(-10,12,'right'),'PPO':(-10,14,'right'),
          'MAPPO':(10,14,'left'),'SAC':(0,22,'center'),'DreamerV3-Actor':(-6,-24,'right'),
          'CGC-Statutory':(-8,-18,'right'),'Ours':(10,-14,'left')}
 short_a={'NonCoop-Rule':'NonCoop','Signal-Control':'Signal','VTL-Phase':'VTL *','FCFS-AIM':'FCFS *',
          'VP-DFST':'VP *','PPO':'PPO','MAPPO':'MAPPO','SAC':'SAC','DreamerV3-Actor':'Dreamer *',
          'CGC-Statutory':'CGC','Ours':'Ours (0 col.)'}
 for i,m in enumerate(SOTA):
  a.scatter(xs[i],ys[i],s=46,c=C[m],marker=MARK[m],zorder=4);a._audit_markers.append(((xs[i],ys[i]),4.3))
  dx,dy,ha_=offsets[m]
  ann=a.annotate(short_a[m],(xs[i],ys[i]),xytext=(dx,dy),textcoords='offset points',ha=ha_,va='center',fontsize=10.5,color='black')
  ann._strict_clearance=True
 ylabs=[('Ours (0 col.)' if m=='Ours' else m+(' *' if any(r['completion_pct']<100 for r in rs[m]) else '')) for m in SOTA]
 for ax,key,title_ in [(b,'icv_collisions','(b) ICV collisions'),(c,'emergency_braking','Harsh brakes')]:
  vals=[sum(r[key] for r in rs[m]) for m in SOTA];ax.barh(range(11),vals,color=[C[m] for m in SOTA],height=.62);ax.invert_yaxis()
  ax.set_yticks(range(11),ylabs if ax is b else ['']*11,fontsize=10.5);ax.set_xlim(0,max(vals)*1.68+1);style(ax);heading(ax,title_)
  for i,v in enumerate(vals):ax.annotate(str(v),(v,i),xytext=(9,0),textcoords='offset points',va='center',fontsize=10.5)
  ax.set_xlabel('Count')
 subset=('Signal-Control','NonCoop-Rule','FCFS-AIM','SAC','MAPPO','PPO','CGC-Statutory','Ours');short=['Signal','Native','FCFS','SAC','MAPPO','PPO','CGC','Ours']
 for j,k in enumerate(('waiting_time','time_loss','rolling')):
  ax=f.add_axes([.075+.315*j,.12,.255,.255]);sel={m:[r for r in rs[m] if 2000<=r['case'][0]<=2800 and r['case'][1]>=.8] for m in subset}
  vals=[rate(sel[m]) if k=='rolling' else mean(sel[m],k) for m in subset]
  ax.bar(range(8),vals,color=[C[m] for m in subset]);ax.set_xticks(range(8),short,rotation=65,ha='right',fontsize=10.5);ax.set_ylabel('Rolling (%)' if k=='rolling' else 'ICV '+k.replace('_',' ')+' (s)');style(ax)
  heading(ax,['(c) Peak-demand waiting','Peak-demand time loss','Complete rolling passages'][j])
  PAYLOAD['fig7/'+k]=dict(zip(subset,vals))
 data_note(f,.075,.025,'Peak subset: 2000–2800 veh/h, p = 80–100%, within the viable domain. * Incomplete baseline: delay is a lower bound; unfinished passages fail.',fontsize=10.5)
 data_note(f,.075,.065,'Harsh-brake counts use emergency-deceleration episodes: -4.5 m/s2 nominal threshold plus 0.1 m/s2 measurement tolerance.',fontsize=10.5)
 PAYLOAD['fig7/pareto']={'time_loss':xs,'critical_conflicts':ys,'x_scale':'40% linear through 10s; 45% log from 10 to 20s; 15% log above 20s'};save(f,7)

def trajectory(case,method,ids=None,times=None):
 path=folder(case,method)/'vehicle_trajectory.csv';source=path if path.exists() else Path(str(path)+'.gz');INPUTS[str(source.relative_to(ROOT))]=sha(source)
 opener=gzip.open if source.suffix=='.gz' else open;result=[]
 with opener(source,'rt') as f:
  for r in csv.DictReader(f):
   t=float(r['simulation_time'])
   if ids is not None and r['vehicle_id'] not in ids:continue
   if times is not None and all(abs(t-v)>.01 for v in times):continue
   result.append(r)
 return result

def showcase_selection():
 case=(2000,.8,42);rs=trajectory(case,'Ours');candidates={}
 for r in rs:
  t=float(r['simulation_time'])
  if 100<=t<=600 and r['inside_target_junction']=='True':candidates[t]=candidates.get(t,0)+1
 t=max(candidates,key=lambda t:(candidates[t],-t));times=[round(t+x,1) for x in (-3,-1,1,3)]
 return case,times

def fig8():
 f=plt.figure(figsize=(13.6,13.8));case,times=showcase_selection();snapshots={};series={}
 dimensions=read(E/'figures_v7/showcase_vehicle_dimensions.json');assert all(v=={'length':5.,'width':1.8} for v in dimensions['types'].values())
 window=[round(times[0]-1.,1),round(times[-1]+1.2,1)];sample_times=np.round(np.arange(window[0],window[1]+.01,.2),1).tolist()
 from scripts.stage11_showcase_telemetry import telemetry,red_stopped
 import xml.etree.ElementTree as ET
 signal_net=ROOT/'data/sumo/chongqing_full_signal82.net.xml';INPUTS[str(signal_net.relative_to(ROOT))]=sha(signal_net)
 link_index={c.get('from')+'_'+c.get('fromLane'):int(c.get('linkIndex')) for c in ET.parse(signal_net).getroot().findall('connection') if c.get('tl')=='82'}
 assert len(link_index)==16
 movement_lanes={m['movement']:[c['from_lane'] for c in m['connection_lanes']] for m in read(ROOT/'data/metadata/movement_map.json')['movements']}
 lights=read(folder(case,'Signal-Control').parent.parent/'signal_transitions.json');signal_samples=[]
 f.legend(handles=[Patch(fc='#10B981',label='Moving ICV'),Patch(fc='#F59E0B',label='Moving HDV'),Patch(fc='#DC2626',label='Stopped vehicle')],loc='upper center',bbox_to_anchor=(.5,.988),ncol=3,frameon=False)
 for j,t in enumerate(times):
  h=f.text(.17+j*.235,.932,f'$t_{{{j+1}}}$ = {t:.1f} s',ha='center',fontsize=12,fontweight='bold');h._time_header=True
 center,poly,lanes,_=net();lane_map={v['id']:v['points'] for v in lanes}
 # The drawing crops nearby pavement; telemetry needs every approach lane
 # within 100m by driving distance, including long upstream split edges.
 for lane in ET.parse(ROOT/'data/sumo/chongqing_full.net.xml').getroot().iter('lane'):
  points=[list(map(float,p.split(',')))[:2] for p in lane.get('shape','').split()]
  if len(points)>=2:lane_map[lane.get('id')]=np.asarray(points)
 for i,m in enumerate(('NonCoop-Rule','Signal-Control','Ours')):
  all_rows=trajectory(case,m,times=sample_times);rows=[r for r in all_rows if any(abs(float(r['simulation_time'])-t)<.01 for t in times)];snapshots[m]=rows
  series[m]=telemetry(all_rows,sample_times,lane_map,lights if m=='Signal-Control' else None,link_index,movement_lanes)
  f.text(.055,.902-i*.20,f'({chr(97+i)}) {label(m)}',fontsize=12,fontweight='bold')
  for j,t in enumerate(times):
   ax=f.add_axes([.055+j*.235,.89-i*.20-.175,.225,.175]);road(ax);ax.set(xlim=(-60,60),ylim=(-50,50));ax.set_anchor('N')
   visible=[]
   for r in rows:
    if abs(float(r['simulation_time'])-t)>.01:continue
    xy=np.array([float(r['x']),float(r['y'])]);q=lane_map.get(r['lane_id'])
    if q is None or not (-66<xy[0]-center[0]<66 and -56<xy[1]-center[1]<56):continue
    seg=q[1:]-q[:-1];norm=(seg*seg).sum(1);fraction=np.clip(((xy-q[:-1])*seg).sum(1)/np.maximum(norm,1e-12),0,1)
    projected=q[:-1]+fraction[:,None]*seg;d=seg[np.argmin(np.linalg.norm(projected-xy,axis=1))];angle=np.degrees(np.arctan2(d[0],d[1]))
    direction=d/np.linalg.norm(d);normal=np.array([direction[1],-direction[0]])
    body_center=xy-center-2.5*direction
    footprint=ShapePolygon([body_center+u*direction+v*normal for u,v in [(-2.5,-.9),(2.5,-.9),(2.5,.9),(-2.5,.9)]])
    if not footprint.intersects(box(-60,-50,60,50)):continue
    vehicle(ax,dict(x=xy[0],y=xy[1],angle=angle,length=5.,speed=float(r['speed']),is_icv=r['vehicle_type']=='ICV'),center)
    visible.append(r)
   stopped=sum(float(r['speed'])<.5 for r in visible)
   message=f'Moving: {len(visible)-stopped}\nStopped: {stopped}'
   if m=='Signal-Control':
    light=max((v for v in lights if v['time']<=t+1e-6),key=lambda v:v['time'])
    red_stops=sum(red_stopped(r,light,link_index,movement_lanes) for r in visible)
    message=f'Red stops: {red_stops}\nMoving: {len(visible)-stopped}'
    signal_samples.append(dict(time=t,state=light['state'],phase=light['phase'],red_stops=red_stops))
   callout=txt(ax,-38,33,message,10.5,
               bbox=dict(boxstyle='round,pad=.3',fc='white',ec='black',lw=.5),zorder=30)
   ax._grass_callouts=[callout]
 methods=('NonCoop-Rule','Signal-Control','Ours')
 legends(f,methods,y=.315,ncol=4,extra=[Line2D([],[],color='black',ls='--',label='1.5 s TTC threshold')])
 for i,(key,lab) in enumerate([('stopped','Stopped / red-stopped\nqueue (veh)'),('mean_speed','Approach + junction\nmean speed (m/s)'),('min_projected_body_ttc_s','Min projected\nbody TTC (s)')]):
  ax=f.add_axes([.17,.225-i*.082,.79,.055]);style(ax);ax.set_xlim(*window)
  for m in methods:
   values=[r['red_stopped' if key=='stopped' and m=='Signal-Control' else key] for r in series[m]]
   if key=='min_projected_body_ttc_s':values=[10 if v is None else min(v,10) for v in values]
   ax.plot(sample_times,values,color=C[m],lw=1.8,ls={'NonCoop-Rule':'--','Signal-Control':':','Ours':'-'}[m])
  for t in times:ax.axvline(t,color='#999999',ls='--',lw=.6)
  ax.set_ylabel(lab,rotation=0,ha='right',va='center',labelpad=22,fontsize=10.5)
  if key=='min_projected_body_ttc_s':
   ax.set_ylim(-.4,10.7);ax.set_yticks([0,5,10],['0','5','≥10']);ax.axhspan(0,1.5,color='#FEE2E2');ax.axhline(1.5,color='black',ls='--',lw=1)
   ax.set_xlabel('Simulation time (s)')
  else:
   from matplotlib.ticker import MaxNLocator
   ax.yaxis.set_major_locator(MaxNLocator(3,integer=key=='stopped'));ax.tick_params(labelbottom=False)
 NOTES.append('Fig8: official 2000/.8/42 samples; window selected by maximum Ours internal occupancy, earliest tie. Signal queue counts stops with a red intended movement connection, including upstream split approach edges; other queues count all stops. Bird-eye colors and telemetry both define stopped as speed <0.5m/s; main waiting-cost metrics retain the unchanged episode-summary definition. Telemetry uses recorded driving distance 0..100m to the target stop line plus internal vehicles. Bird-eye callouts count only visible bodies, so their spatial cohort differs from telemetry. Signal connections use the fixed route movement and nearest eligible lane index. Projected TTC uses oriented 5x1.8m bodies and nearest lane tangent under constant straight velocity, not SUMO SSM or a future-safety guarantee. No contact within 10s is stored as null and plotted at the ≥10 cap. Threshold 1.5s.')
 PAYLOAD['fig8']={'case':case,'times':times,'snapshots':snapshots,'telemetry':series,'window':window,'signal_samples':signal_samples,'heading':'nearest lane-segment tangent','selection':'maximum Ours internal occupancy at 100..600 s, earliest tie'};save(f,8)


def fig9():
 case=(2000,.8,42);opps=read(E/'opportunities/f2000_p0.8_s42.json')['opportunities'];assert opps
 from scripts.stage10_metrics import geometry,passages
 methods=('NonCoop-Rule','Signal-Control','FCFS-AIM','Ours')
 trajectories={m:trajectory(case,m) for m in methods}
 observed={m:passages(rows,opps) for m,rows in trajectories.items()}
 # The illustration needs comparable observed paths; no speed, delay or safety
 # outcome enters selection. The full official rolling denominator is unchanged.
 selected=None
 for ordinal,opportunity in enumerate(opps):
  u,v,lane_u,lane_v,index=opportunity
  keys=((u,lane_u,lane_v,index),(v,lane_v,lane_u,index))
  if all(observed[m][k]['entered'] and observed[m][k]['cleared'] for m in methods for k in keys):
   selected=opportunity;break
 assert selected is not None,'No common fully observed path-matched conflict pair'
 native=observed['NonCoop-Rule']
 if native[(v,lane_v,lane_u,index)]['begin']<native[(u,lane_u,lane_v,index)]['begin']:
  u,v,lane_u,lane_v=v,u,lane_v,lane_u
 rule='First frozen opportunity with complete path-matched passages for both vehicles in all four displayed methods; no speed, delay or collision criterion. Illustration only; every official opportunity remains in metric denominators.'
 PAYLOAD['fig9/pair']={'native_lead':u,'conflicting':v,'frozen_opportunity':selected,'ordinal':ordinal,'selection':rule}
 NOTES.append('Fig9 pair selection: '+rule+' Vehicle 1 is the native-order lead; other controllers may reverse the order. All four methods share the same observed time window.')
 pair_times=[float(r['simulation_time']) for rows in trajectories.values() for r in rows if r['vehicle_id'] in (u,v)]
 common_window=[min(pair_times)-1.,max(pair_times)+1.];PAYLOAD['fig9/common_time_window']=common_window
 f,axs=plt.subplots(2,4,figsize=(13.6,7.2));f.subplots_adjust(left=.065,right=.985,top=.88,bottom=.12,wspace=.32,hspace=.35)
 geom=geometry();connections={u:geom.connections[lane_u],v:geom.connections[lane_v]}
 for j,m in enumerate(methods):
  rows=[r for r in trajectories[m] if r['vehicle_id'] in (u,v)];payload={}
  for k,vid in enumerate((u,v)):
   rr=[r for r in rows if r['vehicle_id']==vid];t=[float(r['simulation_time']) for r in rr];speed=[float(r['speed']) for r in rr];s=[];conn=connections[vid]
   for r in rr:
    lane=r['lane_id'];pos=float(r['lane_position'])
    if lane in conn.internal:s.append(conn.offsets[conn.internal.index(lane)]+pos)
    elif r['edge_id']==conn.outgoing_edge:s.append(conn.path_length+pos)
    elif r['distance_to_stop_line']:s.append(-float(r['distance_to_stop_line']))
    else:s.append(np.nan)
   lane,other=(lane_u,lane_v) if vid==u else (lane_v,lane_u)
   point,_,_,half,_=geom.conflicts[(lane,other)][index]
   s=[value-point for value in s];zone=[-half,half+5.]
   axs[0,j].axhspan(*zone,color='#FCE7F3',alpha=.5,zorder=0)
   for ax,values in [(axs[0,j],s),(axs[1,j],speed)]:ax.plot(t,values,c=['#0072B2','#D55E00'][k],ls=['-','--'][k],lw=1.5)
   payload[vid]={'time':t,'path_progress':s,'speed':speed,'zone':zone}
  axs[1,j].axhspan(3,16,color='#ECFDF5',zorder=0);axs[1,j].axhline(3,color='black',ls='--',lw=1);axs[1,j].set_ylim(-.4,16)
  PAYLOAD['fig9/'+m]=payload;heading(axs[0,j],label(m));axs[0,j].set_ylim(-80,45)
  for ax in axs[:,j]:style(ax);ax.set_xlabel('Simulation time (s)');ax.set_xlim(*common_window)
 axs[0,0].set_ylabel('Progress relative to conflict point (m)');axs[1,0].set_ylabel('Speed (m/s)')
 f.legend(handles=[Line2D([],[],c='#0072B2',label='Vehicle 1 (lead)'),Line2D([],[],c='#D55E00',ls='--',label='Vehicle 2 (conflicting)'),Patch(fc='#FCE7F3',label='Swept conflict zone'),Line2D([],[],color='black',ls='--',label='Rolling threshold (3.0 m/s)')],loc='upper center',ncol=4,frameon=False)
 data_note(f,.065,.025,'First common fully observed, path-matched frozen conflict pair. Progress is relative to each swept conflict point; shaded entry/clearance includes the full 5m body. Selection does not filter by speed, delay or collisions; official metric denominators retain every opportunity, including path changes and incomplete passages.',fontsize=10.5);save(f,9)

def fig10():
 NOTES.append('Fig10: 24 pre-registered episodes, four per increasing demand tier; return changes mix learning and demand difficulty and do not establish convergence. Historical CT-Eureka search remains separate.')
 f,axs=plt.subplots(1,3,figsize=(13.6,5.5));f.subplots_adjust(left=.065,right=.98,top=.83,bottom=.21,wspace=.4)
 for m in ('PPO','MAPPO','SAC'):
  rows=sorted([read(p) for p in (E/'rl_training'/m).glob('episode_*.json')],key=lambda r:r['episode']);assert len(rows)==24
  y=[r['reward'] for r in rows];line(axs[0],m,range(1,25),y);PAYLOAD['fig10/'+m]=y
 axs[0].set(xlabel='Curriculum episode',ylabel='Episode return');heading(axs[0],'(a) Multi-demand training')
 audit_=DATA['conformal_audit'];PAYLOAD['fig10/coverage']=audit_
 # Per-case model coverage is retained, with unsupported cells visibly absent.
 for j,key in enumerate(('occupancy','ncf','ncf_online_trace')):
  items=audit_.get('scenarios',audit_.get('cases',[]));vals=[];x=[]
  for row in items:
   obj=row.get(key,{})
   if obj.get('empirical_coverage') is not None:x.append(row['case'][0]);vals.append(100*obj['empirical_coverage'])
  color=['#0072B2','#D55E00','#009E73'][j]
  axs[1].scatter(x,vals,s=30,marker=['o','s','^'][j],color=color,label=key)
  nominal={100*row[key]['nominal_lower_bound_coverage'] for row in items}
  assert len(nominal)==1
  if key!='ncf_online_trace':axs[1].axhline(next(iter(nominal)),color=color,ls='--',lw=.9)
 axs[1].set(xlabel='Demand (veh/h)',ylabel='Observed coverage (%)',ylim=(0,105));heading(axs[1],'(b) Disjoint conformal audit')
 evo=read(ROOT/'stage8_evidence/evolution/llm_leaderboard.json');best=[];candidates=[]
 for g in (1,2,3):
  v=[-r['icv_tl_mean_delta_s'] for k,r in evo.items() if k.startswith(f'L8_g{g}_')];best.append(max(v+(best[-1:])))
  candidates.append(v);axs[2].scatter([g]*len(v),v,c='#CC79A7',s=25)
 axs[2].plot([1,2,3],best,c='black',marker='o');axs[2].set(xlabel='Offline generation',ylabel='ICV time-loss reduction (s)',xticks=[1,2,3]);heading(axs[2],'(c) Historical Stage 8 search')
 for a in axs:style(a)
 handles=[Line2D([],[],color=C[m],marker=MARK[m],lw=1.6,label=m) for m in ('PPO','MAPPO','SAC')]
 handles.extend(Line2D([],[],color=c,marker=mark,ls='None',label=name) for c,mark,name in
                [('#0072B2','o','Occupancy coverage'),('#D55E00','s','NCF native coverage'),('#009E73','^','NCF controlled trace')])
 f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.995),ncol=6,frameon=False,columnspacing=1.1)
 f.legend(handles=[Line2D([],[],color='#0072B2',ls='--',label='Occupancy target: 99.5%'),
                   Line2D([],[],color='#D55E00',ls='--',label='NCF target: 95%'),
                   Line2D([],[],color='#CC79A7',marker='o',ls='None',label='Stage 8 candidates'),
                   Line2D([],[],color='black',marker='o',label='Best so far')],
          loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False,columnspacing=1.5)
 PAYLOAD['fig10/historical_search']={'generations':[1,2,3],'candidates':candidates,'incumbent':best}
 data_note(f,.065,.08,'Coverage uses observed predictions; dashed lines mark nominal targets. Censored and excluded predictions are reported separately.',fontsize=10.5)
 data_note(f,.065,.04,'Raw model bounds and sampled labels are audited without refitting. Historical operator-search evidence is separate from Stage 11 training.',fontsize=10.5);save(f,10)

def fig11():
 f,axs=plt.subplots(1,3,figsize=(13.6,5.8));f.subplots_adjust(left=.065,right=.985,top=.8,bottom=.28,wspace=.38)
 for i,m in enumerate(SOTA):
  rs=records(m);n=sum(r['groups']['HDV']['n'] for r in rs);delta=sum(r['groups']['HDV']['time_loss_delta']*r['groups']['HDV']['n'] for r in rs if r['groups']['HDV']['n'])/n if n else np.nan
  axs[0].bar(i,delta,color=C[m]);values=sorted(v for r in rs for v in r['groups']['ICV']['time_loss_deltas']);axs[2].plot(values,np.arange(1,len(values)+1)/len(values),c=C[m],lw=1.5)
  for j,key in enumerate(('critical_ttc','critical_pet','critical_drac')):axs[1].bar(i+(j-1)*.25,sum(r[key] for r in rs),width=.23,color=C[m],hatch=['','///','xx'][j],alpha=1.)
 for ax in axs[:2]:ax.set_xticks(range(11),['Native','Signal','VTL','FCFS','VP','PPO','MAPPO','SAC','Dreamer','CGC','Ours'],rotation=80,ha='right',fontsize=10.5)
 axs[0].set_ylabel('HDV time-loss delta vs. native (s)');axs[1].set_ylabel('Geometrically validated encounters');axs[2].set(xlabel='ICV time-loss delta vs. native (s)',ylabel='Empirical CDF')
 from matplotlib.ticker import FuncFormatter
 axs[0].set_yscale('symlog',linthresh=1,linscale=1.2)
 heights=[p.get_height() for p in axs[0].patches]
 axs[0].set_ylim(min(-.5,min(heights)*1.3),max(1.,max(heights)*3.5))
 axs[0].set_yticks([-.5,0,1,10,100]);axs[0].yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:g}'))
 axs[2].set_xscale('symlog',linthresh=10,linscale=1.);axs[2].set_xticks([-500,-100,-10,0,10,100,500]);axs[2].xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
 NOTES.append('Fig11: HDV externality uses a symmetric log scale linear within ±1s (linscale 1.2); tail deltas use a symmetric log scale linear within ±10s (linscale 1). No observations or outliers are removed.')
 PAYLOAD['fig11/scales']={'externality_linthresh':1,'externality_linscale':1.2,'tail_linthresh':10,'tail_linscale':1.}
 for a,t in zip(axs,['(a) HDV externality','(b) TTC / PET / DRAC','(c) Single-ICV tail']):style(a);heading(a,t)
 legends(f);f.legend(handles=[Patch(fc='white',ec='black',hatch=h,label=t) for h,t in [('','TTC < 1.5 s'),('///','PET < 1.0 s'),('xx','DRAC > 3.0 m/s²')]],loc='lower center',bbox_to_anchor=(.53,.025),ncol=3,frameon=False);data_note(f,.065,.025,'All generated vehicles remain in the cohort. Incomplete delays are censored lower bounds; CDFs are descriptive observed costs.',fontsize=10.5);save(f,11)

def fig12():
 f,axs=plt.subplots(1,3,figsize=(13.6,6));f.subplots_adjust(left=.24,right=.98,top=.87,bottom=.15,wspace=.4)
 labels=['A0  Statutory','A1  Dynamic ICV right of way','A2  CPDAG, no NRCE','A3  NRCE, default operator','A4  NRCE, random six','A5  NRCE, LLM six','A6  Full Ours','Without occupancy WM']
 for j,k in enumerate(('time_loss','icv_collisions','rolling')):
  vals=[]
  for m in ABLATIONS:
   rs=records(m);vals.append(mean(rs,k) if k=='time_loss' else sum(r[k] for r in rs) if k=='icv_collisions' else rate(rs))
  ax=axs[j];ax.barh(range(8),vals,color=['#9cabb9']*6+['#C71929','#d9aa80']);ax.invert_yaxis();ax.set_yticks(range(8),labels if j==0 else ['']*8);style(ax)
  ax.set_xlabel(['ICV time loss (s)','ICV collisions','Rolling (%)'][j]);heading(ax,['(a) Efficiency','(b) Physical safety','(c) Complete passages'][j])
  for i,v in enumerate(vals):ax.annotate(f'{v:.2f}' if k!='icv_collisions' else str(v),(v,i),xytext=(11,0),textcoords='offset points',va='center',fontsize=10.5)
  ax.set_xlim(0,max(vals)*1.3+1);PAYLOAD['fig12/'+k]=vals
 data_note(f,.24,.045,'Eight variants share frozen routes, physical safety checks and the same geometric opportunity denominators.',fontsize=10.5);save(f,12)

def fig13():
 NOTES.append('Fig13: boxplots pool all six warm-run sample sets per method; whiskers use 1.5 IQR and individual flier markers are hidden for legibility. No samples are excluded from quartiles or per-demand P99; maximum latency and budget-exceedance fractions remain in the master results.')
 NOTES.append('Fig13 frozen cases (demand, penetration, seed): '+json.dumps(DATA['latency']['case_plan'])+'. Penetration increases to 100% at 2800 veh/h to remain in the primary domain; this endpoint changes both demand and penetration.')
 f,axs=plt.subplots(1,2,figsize=(13.6,6.2));f.subplots_adjust(left=.075,right=.98,top=.8,bottom=.24,wspace=.28);methods=[m for m in SOTA if m not in ('NonCoop-Rule','Signal-Control')];lat=DATA['latency']['results']
 values=[sum([lat[m][str(q)]['samples_ms'] for q in FLOWS],[]) for m in methods]
 boxes=axs[0].boxplot(values,patch_artist=True,showfliers=False,medianprops={'color':'black'},tick_labels=methods)
 for p,m in zip(boxes['boxes'],methods):p.set_facecolor(C[m])
 axs[0].tick_params(axis='x',rotation=75);axs[0].set_ylabel('Warm per-step latency (ms)');axs[0].set_yscale('log');heading(axs[0],'(a) Six-demand latency distributions')
 for m in methods:line(axs[1],m,FLOWS,[lat[m][str(q)]['p99_ms'] for q in FLOWS])
 axs[1].set(xlabel='Demand (veh/h)',ylabel='P99 warm latency (ms)',yscale='log',xticks=FLOWS);axs[1].tick_params(axis='x',rotation=40);heading(axs[1],'(b) Demand scaling')
 for a in axs:style(a);a.axhline(200,c='black',ls='--',lw=1.5)
 legends(f,methods,ncol=5,extra=[Line2D([],[],color='black',ls='--',label='200 ms budget')]);data_note(f,.075,.035,'Dashed line: 200 ms budget. Isolated full episodes, t ≥ 60 s. Passive native and physical-signal baselines have no external controller latency.',fontsize=10.5);save(f,13)

def data_note(fig,*args,**kwargs):
 NOTES.append(str(args[2]))

def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
 if isinstance(x,np.generic):x=x.item()
 if isinstance(x,float) and not np.isfinite(x):return None
 return x

def main():
 from scripts.stage11_resources import protect_worker,wait_for_memory
 protect_worker();wait_for_memory()
 ap=argparse.ArgumentParser();ap.add_argument('--figures',nargs='+',type=int,default=list(range(1,14)));args=ap.parse_args();load()
 for n in args.figures:getattr(sys.modules[__name__],f'fig{n}')()
 manifest=dict(version='v7',builder_sha256=sha(__file__),inputs_sha256=INPUTS,layout_checks=AUDIT,numeric_payload=clean(PAYLOAD),outputs={p.name:sha(p) for n in args.figures for p in [OUT/(NAMES[n-1]+'.pdf'),OUT/(NAMES[n-1]+'.png')]},notes=NOTES+['Empirical figures require complete Stage 11 M2 data.','Historical Stage 8 search is explicitly labelled.','Incomplete baseline costs are censored lower bounds.','Qualitative views use exact CSV samples, not fabricated vehicles.'])
 (QA/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
 print(json.dumps({name:{'text_collisions':len(a['text_collisions']),'errors':len(a['errors'])} for name,a in AUDIT.items()}))

if __name__=='__main__':main()
