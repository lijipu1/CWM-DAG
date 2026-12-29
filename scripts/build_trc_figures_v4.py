#!/usr/bin/env python3
"""Twelve vector TRC figures from frozen evidence and verified SUMO replay.

python3 scripts/build_trc_figures_v4.py [--only 1 ... 12] [--copy]
Architectural graphics are conceptual; all numerical claims are evidence based.
No manuscript, input, controller, or Stage 8/9 evidence files are modified.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.runtime_tmp/trc_figures_v4/mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle,Polygon,Circle
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Affine2D
from scripts import build_trc_figures_v2 as v2
OUT=ROOT/'paper_trc/figures';QA=ROOT/'.runtime_tmp/trc_figures_v4';QA.mkdir(parents=True,exist_ok=True)
BRAIN=v2.BRAIN;DEST=v2.DEST;TRACE=ROOT/'.runtime_tmp/showcase_traces'
NAVY='#1F3A60';BLUE='#DCEAF7';PEACH='#FCE5CD';SAGE='#E2F0D9';GOLD='#FFE699';LAV='#F4ECF7';INK='#000000'
NAMES=['fig1_framework_overview','fig2_module_dual_conformal_wm','fig3_module_cpdag_nrce','fig4_module_cteureka_crn','fig5_sota_penetration_curves','fig6_safety_and_rolling_interweaving','fig7_qualitative_control_showcase','fig8_spacetime_passby_trajectories','fig9_rl_training_and_llm_evolution','fig10_hdv_externality_and_tail_cdf','fig11_ablation_study','fig12_computational_latency']
AUDIT={};FACTS={};TEXT_BOXES=[];ARROWS=[]

def sha(p):return v2.sha(p)
def text(ax,x,y,s,size=11,bold=False,ha='center',va='center',color=INK,owner=None,**kw):
 t=ax.text(x,y,s,fontsize=size,fontweight='bold' if bold else 'normal',ha=ha,va=va,color=color,linespacing=1.35,**kw)
 if owner is not None:TEXT_BOXES.append((t,owner))
 return t

def box(ax,x,y,w,h,fill='white',dash=False,lw=1.25,r=.10):
 p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fill,edgecolor=NAVY,linewidth=lw,linestyle=(0,(5,3)) if dash else '-',zorder=1)
 ax.add_patch(p);return p

def card(ax,x,y,w,h,head,body='',fill=BLUE,hs=12,bs=11):
 p=box(ax,x,y,w,h,fill)
 if body:
  text(ax,x+w/2,y+h-.17,head,hs,True,va='top',owner=p)
  text(ax,x+w/2,y+(h-.30)/2,body,bs,owner=p)
 else:text(ax,x+w/2,y+h/2,head,hs,True,owner=p)
 return p

def frame(ax,x,y,w,h,title,fill='white',dash=True,size=13):
 p=box(ax,x,y,w,h,fill,dash,lw=1.5)
 text(ax,x+.18,y+h-.18,title,size,True,ha='left',va='top',owner=p);return p

def arrow(ax,a,b,color='#AED6F1',scale=20,lw=5):
 p=FancyArrowPatch(a,b,arrowstyle='simple,head_length=.6,head_width=.65,tail_width=.25',mutation_scale=scale,facecolor=color,edgecolor=NAVY,linewidth=.45,zorder=2,shrinkA=1,shrinkB=1)
 ax.add_patch(p);ARROWS.append(p);return p

def cube(ax,x,y,w=.75,h=.65,fill=BLUE,n=5):
 d=.15
 ax.add_patch(Polygon([(x,y+h),(x+d,y+h+d),(x+w+d,y+h+d),(x+w,y+h)],fc='#BCCDDD',ec=NAVY,lw=.8))
 ax.add_patch(Polygon([(x+w,y),(x+w+d,y+d),(x+w+d,y+h+d),(x+w,y+h)],fc='#9EB9CE',ec=NAVY,lw=.8))
 for i in range(n):
  for j in range(n):ax.add_patch(Rectangle((x+w*i/n,y+h*j/n),w/n,h/n,fc=fill if (i+j)%3 else SAGE,ec=NAVY,lw=.45))

def circle(ax,x,y,s=r'$\oplus$',r=.18,fill=PEACH):
 ax.add_patch(Circle((x,y),r,fc=fill,ec=NAVY,lw=1.3,zorder=3));text(ax,x,y,s,18)

def canvas(w,h,title,subtitle=None):
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','Nimbus Roman'],'mathtext.fontset':'stix','font.size':11,'text.color':INK,'pdf.fonttype':42,'ps.fonttype':42})
 fig=plt.figure(figsize=(w,h));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,w),ylim=(0,h));ax.set_xticks([]);ax.set_yticks([]);ax.axis('off')
 text(ax,w/2,h-.30,title,15,True)
 if subtitle:text(ax,w/2,h-.64,subtitle,10.5,color='#617284')
 return fig,ax


STYLE_AUDIT={}
def enforce_style(fig,n):
 from matplotlib.colors import to_hex
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','Nimbus Roman'],'mathtext.fontset':'stix','pdf.fonttype':42})
 for t in fig.findobj(Text):
  t.set_fontfamily('serif');t.set_color('#000000');t.set_fontsize(max(11,t.get_fontsize()))
  # Avoid glyph fallbacks for decorative Unicode symbols.
  t.set_text(t.get_text().replace('☆',r'$\star$').replace('↓',r'$\downarrow$').replace('≥',r'$\geq$').replace('≤',r'$\leq$'))
 for ax in fig.axes:
  for sp in ax.spines.values():sp.set_color('#000000');sp.set_linewidth(1.15)
  ax.tick_params(axis='both',which='both',colors='#000000',labelcolor='#000000',direction='out',width=1.,labelsize=11.5)
  for axis in [ax.xaxis,ax.yaxis]:
   axis.label.set_color('#000000');axis.label.set_fontsize(12.5)
  for t in [ax.title,ax._left_title,ax._right_title]:t.set_color('#000000');t.set_fontsize(13);t.set_fontweight('bold')
  for line in ax.get_xgridlines()+ax.get_ygridlines():line.set_color('#E0E0E0');line.set_linewidth(.65);line.set_linestyle('--')
 for leg in fig.legends+[a.get_legend() for a in fig.axes if a.get_legend() is not None]:
  for t in leg.get_texts():t.set_color('#000000');t.set_fontsize(11)
 violations=[];counts={'spines':0,'tick_marks':0,'tick_labels':0,'axis_labels':0,'titles':0,'legend_texts':0}
 def check(obj,kind,color):
  counts[kind]+=1
  if to_hex(color).lower()!='#000000':violations.append(kind)
 for ax in fig.axes:
  for sp in ax.spines.values():check(sp,'spines',sp.get_edgecolor())
  for axis in [ax.xaxis,ax.yaxis]:
   check(axis.label,'axis_labels',axis.label.get_color())
   for tick in axis.get_major_ticks()+axis.get_minor_ticks():
    for ln in [tick.tick1line,tick.tick2line]:check(ln,'tick_marks',ln.get_color())
    for t in [tick.label1,tick.label2]:check(t,'tick_labels',t.get_color())
  for t in [ax.title,ax._left_title,ax._right_title]:check(t,'titles',t.get_color())
 for leg in fig.legends+[a.get_legend() for a in fig.axes if a.get_legend() is not None]:
  for t in leg.get_texts():check(t,'legend_texts',t.get_color())
 STYLE_AUDIT[NAMES[n-1]]=dict(counts=counts,violations=violations,all_text_black=all(to_hex(t.get_color())=='#000000' for t in fig.findobj(Text)))
 assert not violations

def save(fig,n):
 enforce_style(fig,n)
 fig.set_dpi(300);fig.canvas.draw();renderer=fig.canvas.get_renderer();visible=[];outside=[];overlap=[];contain=[]
 for t in fig.findobj(Text):
  if not(t.get_visible() and t.get_text()):continue
  bb=Text.get_window_extent(t,renderer)
  if not bb.width or not bb.height:continue
  # Ignore tick labels outside the plotted axis interval (Matplotlib retains them).
  if t.axes is not None and t in (t.axes.get_xticklabels()+t.axes.get_yticklabels()):
   pass
  visible.append((t,bb))
  if bb.x0<-.5 or bb.y0<-.5 or bb.x1>fig.bbox.width+.5 or bb.y1>fig.bbox.height+.5:outside.append(t.get_text())
 for i,(t,bb) in enumerate(visible):
  for u,ub in visible[i+1:]:
   if min(bb.x1,ub.x1)-max(bb.x0,ub.x0)>1.5 and min(bb.y1,ub.y1)-max(bb.y0,ub.y0)>1.5:overlap.append([t.get_text(),u.get_text()])
 for t,p in TEXT_BOXES:
  if t.figure is not fig:continue
  bb=t.get_window_extent(renderer);pb=p.get_window_extent(renderer)
  if not(pb.x0+3<bb.x0 and pb.y0+3<bb.y0 and pb.x1-3>bb.x1 and pb.y1-3>bb.y1):contain.append(t.get_text())
 arrow_hits=[]
 for p in ARROWS:
  if p.figure is not fig:continue
  path=p.get_path().transformed(p.get_transform())
  for t,bb in visible:
   if path.intersects_bbox(bb,p.get_fill()):arrow_hits.append(t.get_text())
 name=NAMES[n-1];AUDIT[name]=dict(canvas_overflows=outside,text_collisions=overlap,card_border_violations=contain,arrow_text_intersections=arrow_hits)
 fig.savefig(OUT/(name+'.png'),dpi=300)
 fig.savefig(OUT/(name+'.pdf'),metadata={'Creator':'Evidence-backed TRC figure builder v4','CreationDate':None,'ModDate':None})
 plt.close(fig);print(name,json.dumps(AUDIT[name]),flush=True)

def network():
 root=ET.parse(ROOT/'data/sumo/chongqing_full.net.xml').getroot()
 junction=next(j for j in root.iter('junction') if j.get('id')=='82')
 xy=lambda s:np.array([list(map(float,t.split(','))) for t in s.split()])
 center=np.array([float(junction.get('x')),float(junction.get('y'))]);lanes=[]
 for e in root.iter('edge'):
  for l in e.findall('lane'):
   pts=xy(l.get('shape'))
   if np.any(np.linalg.norm(pts-center,axis=1)<160):lanes.append(dict(id=l.get('id'),edge=e.get('id'),points=pts,width=float(l.get('width',3.2))))
 return center,xy(junction.get('shape')),lanes,junction.get('incLanes').split()

def fig1():
 fig,ax=canvas(13.5,14.5,'Rule-Reconstructed H-CPDAG Cooperative Control','Cascaded prediction, reciprocal scheduling and guarded execution')
 frame(ax,.32,10.87,12.86,2.70,'(a) Mixed traffic & differentiated right-of-way reconstruction')
 # Authentic network inset.
 p=frame(ax,.55,11.10,3.35,1.90,'Junction 82 · four approaches',fill=BLUE,dash=False,size=11)
 mini=fig.add_axes([.77/13.5,11.22/14.5,1.45/13.5,1.30/14.5]);center=road(mini,55,True)
 for line in (TRACE/'Ours.jsonl').read_text().splitlines():
  snap=json.loads(line)
  if snap['time']==272.:
   for vehicle in snap['vehicles']:draw_vehicle(mini,vehicle,center)
 text(ax,3.05,12.10,'HDV + ICV\nMixed streams',11)
 text(ax,3.05,11.55,'Statutory\nHDV autonomy',10.5)
 card(ax,4.25,12.02,4.73,.98,'ICV–HDV','Protected statutory autonomy · 0 HDV commands',PEACH,12,10.5)
 card(ax,4.25,11.10,4.73,.75,'ICV–ICV: minimum-interference dynamic ROW',fill=SAGE,hs=10.8)
 arrow(ax,(3.96,12.00),(4.18,12.00),color='#F5CBA7')
 card(ax,9.34,11.10,3.58,1.90,'Multi-regime transition','Low-flow mixed\n↓\nMedium–high mixed\n↓\n100% ICV signal-free interweaving',LAV,12,10.5)
 arrow(ax,(9.04,12.0),(9.28,12.0))
 arrow(ax,(6.75,10.77),(6.75,10.28),color='#A9DFBF',scale=38)
 frame(ax,.32,3.80,12.86,6.42,'(b) H-CPDAG core · two logical levels, five modules',dash=False)
 frame(ax,.52,4.05,5.65,5.58,'(1) Predictive world modeling &\noffline symbolic synthesis',fill='#FAFCFD',size=12)
 frame(ax,6.48,4.05,6.48,5.58,'(2) Multi-scale conflict-point scheduling &\nnon-regression execution',fill='#FCFDFC',size=12)
 p=box(ax,.76,7.04,5.17,1.65,BLUE)
 text(ax,1.03,8.40,'1',15,True,owner=p,fontfamily='serif')
 text(ax,3.55,8.40,'Dual conformal world models',12,True,owner=p)
 cube(ax,1.0,7.40,.7,.55)
 text(ax,3.91,7.96,r'occ_wm_r5: $\widehat{\mathcal{T}}_h=[\hat l_h-q_\alpha,\hat u_h+q_\alpha]$',11,owner=p)
 text(ax,3.81,7.48,r'ncf_v3b: boundary-anchored $d_i$',11,owner=p)
 arrow(ax,(3.35,6.98),(3.35,6.69),color='#F5CBA7')
 p=box(ax,.76,4.31,5.17,2.31,PEACH)
 text(ax,1.03,6.32,'2',15,True,owner=p,fontfamily='serif')
 text(ax,3.55,6.32,'Causal-trace LLM synthesizer',12,True,owner=p)
 text(ax,3.34,5.94,'CT-Eureka · offline symbolic discovery',11,owner=p)
 card(ax,1.00,5.16,2.05,.56,'Fork / Propagation /\nGap Cliff',fill='white',hs=10.5)
 card(ax,3.49,5.16,2.17,.56,'LLM mutation +\nAST verification',fill='white',hs=10.5)
 arrow(ax,(3.12,5.44),(3.43,5.44),color='#F5CBA7')
 text(ax,3.34,4.66,'Frozen operator · 0 ms online LLM cost',11,True,owner=p)
 arrow(ax,(6.20,6.83),(6.43,6.83),color='#A9DFBF')
 p=box(ax,6.72,7.03,6.00,1.66,GOLD)
 text(ax,7.00,8.40,'3',15,True,owner=p,fontfamily='serif')
 text(ax,9.94,8.40,'Multi-scale core-subgraph CP-DAG',12,True,owner=p)
 cube(ax,7.01,7.38,.65,.54,SAGE)
 text(ax,10.23,7.92,r'$r^*=\operatorname{clip}_{[a,b]}\!\left(\frac{w_yD}{w_r+w_y}\right),\quad y^*=D-r^*$',12,owner=p)
 text(ax,10.10,7.37,r'Bilateral timing + zero-shift $\mathcal{E}_{\mathrm{keep}}$',11,owner=p)
 arrow(ax,(9.72,6.97),(9.72,6.70),color='#F5CBA7')
 p=box(ax,6.72,5.72,6.00,.91,LAV)
 text(ax,7.00,6.34,'4',15,True,owner=p,fontfamily='serif')
 text(ax,9.92,6.34,'Two-regime NRCE',12,True,owner=p)
 text(ax,9.72,5.99,r'Upstream NCF $\tilde w_i$ · proximal 26 m release · approach_holds',10.5,owner=p)
 arrow(ax,(9.72,5.66),(9.72,5.39),color='#AED6F1')
 p=box(ax,6.72,4.31,6.00,1.01,BLUE)
 text(ax,7.00,5.03,'5',15,True,owner=p,fontfamily='serif')
 text(ax,9.92,5.03,'Exact-CRN latent tie-breaker & shield',12,True,owner=p)
 text(ax,9.72,4.61,r'RSSM rollouts, shared $\xi$ · $\widehat{\Delta V}$ · $\mathcal{O}_i\cap\mathcal{O}_j=\varnothing$',11,owner=p)
 arrow(ax,(6.75,3.70),(6.75,3.21),color='#A9DFBF',scale=38)
 frame(ax,.32,.35,12.86,2.80,'(c) Closed-loop spatiotemporal interweaving & measured outcomes')
 frame(ax,.55,.63,5.07,1.88,'Control effect · conceptual comparison',fill='#F7F9FA',dash=False,size=11)
 # Two schematic spacetime strips; marked conceptual, not experimental trajectories.
 for y,label,stopped in [(1.69,'Statutory / virtual-red stopping',True),(1.00,'H-CPDAG staggered interweaving',False)]:
  text(ax,.80,y,label,10.5,ha='left')
  for k in range(6):
   x=.85+k*.72;yy=y-.33
   ax.add_patch(Rectangle((x,yy),.38,.14,fc='#E74C3C' if stopped and k<4 else '#00A88F',ec='white',lw=.5))
   if not stopped:arrow(ax,(x-.19,yy+.07),(x-.03,yy+.07),scale=8,color='#A9DFBF')
 card(ax,5.96,.63,3.12,1.88,'Efficiency breakthrough','−73.7% ICV wait\n0.000 s at 100% ICV*\n*Rounded · official matrix',SAGE,12,11)
 card(ax,9.37,.63,3.55,1.88,'Safety & HDV externality','ICV-involved collisions: 22 to 1\n−95.5% over the full matrix\nHDV time-loss delta: −0.036 s',PEACH,12,10.5)
 save(fig,1)

def fig2():
 fig,ax=canvas(14,6.2,'Dual Conformal World Model Architecture')
 frame(ax,.28,.45,3.05,5.08,'Multi-approach state &\ngeometry encoding',fill='#FAFCFD',size=12)
 cube(ax,.86,3.53,1.24,.90,BLUE)
 text(ax,1.81,3.09,r'Kinematic tokens $[s_i,v_i,a_i,\ell_i]$',10.5)
 card(ax,.53,1.75,2.55,.96,'Swept conflict zones',r'$[s_{ic}^{-},s_{ic}^{+}]$',SAGE,11,12)
 text(ax,1.81,1.12,'Observed state only\nShared geometric context',10.5)
 # The branching bus stays outside all text and boxes.
 ax.plot([3.37,3.57,3.57],[3.05,3.05,4.17],color='#AED6F1',lw=6,zorder=0)
 ax.plot([3.57,3.57],[3.05,1.75],color='#A9DFBF',lw=6,zorder=0)
 arrow(ax,(3.57,4.17),(3.89,4.17));arrow(ax,(3.57,1.75),(3.89,1.75),color='#A9DFBF')
 frame(ax,3.96,3.05,9.76,2.48,'Branch A · conformal HDV swept-occupancy predictor',fill='#FCFDFE',size=12.5)
 card(ax,4.18,4.05,2.20,.78,'Quantile MLP /\nattention',fill=BLUE,hs=11)
 arrow(ax,(6.43,4.44),(6.72,4.44))
 card(ax,6.78,4.05,1.55,.78,'Point interval',r'$[\hat l_h,\hat u_h]$',PEACH,10.5,12)
 arrow(ax,(8.38,4.44),(8.65,4.44),color='#F5CBA7');circle(ax,8.88,4.44)
 text(ax,8.88,3.85,r'$q_\alpha$',12)
 text(ax,7.23,3.42,'Held-out calibration quantile',10.5)
 arrow(ax,(9.12,4.44),(9.44,4.44),color='#A9DFBF')
 p=box(ax,9.50,3.90,3.98,.93,GOLD)
 text(ax,11.49,4.56,'Calibrated occupancy interval',11,True,owner=p)
 text(ax,11.49,4.16,r'$\widehat{\mathcal{T}}_h=[\hat l_h-q_\alpha,\;\hat u_h+q_\alpha]$',11.5,owner=p)
 ax.plot([10.05,12.91],[3.49,3.49],color='#8FB5D2',lw=8,solid_capstyle='round');ax.plot([10.80,12.16],[3.49,3.49],color=NAVY,lw=5)
 text(ax,10.14,3.24,r'$-q_\alpha$',10.5);text(ax,12.82,3.24,r'$+q_\alpha$',10.5)
 frame(ax,3.96,.45,9.76,2.30,'Branch B · boundary-anchored counterfactual deadline predictor',fill='#FDFEFC',size=12)
 card(ax,4.18,1.14,2.01,.91,'Entry latch',r'$s_i=s_{\mathrm{bound}}$',BLUE,11,11.5)
 arrow(ax,(6.23,1.60),(6.49,1.60),color='#A9DFBF')
 card(ax,6.54,1.14,2.12,.91,'Causal context','No offline native future',SAGE,11,10.5)
 arrow(ax,(8.71,1.60),(8.98,1.60),color='#A9DFBF')
 card(ax,9.03,1.14,1.62,.91,'Frozen anchor',r'$d_i$',PEACH,10.5,13)
 arrow(ax,(10.70,1.60),(10.97,1.60),color='#F5CBA7')
 card(ax,11.02,1.14,2.46,.91,'Screening gate',r'$t_i\leq d_i+\varepsilon_i$',GOLD,11,12)
 text(ax,8.84,.76,'Boundary-latched reference prevents receding-baseline drift',11)
 save(fig,2)

def fig3():
 fig,ax=canvas(14.5,6.4,'Multi-Scale Core-Subgraph CP-DAG & Two-Regime NRCE')
 frame(ax,.28,.45,3.42,5.26,'Connected core-subgraph\nextraction',fill=SAGE,size=12)
 cube(ax,1.29,3.65,1.15,1.00,SAGE)
 text(ax,1.99,3.27,'Conflict adjacency matrix',11)
 card(ax,.53,2.14,2.92,.74,'Strict total order',r'$\pi\;\Rightarrow\;\leq 4C$ acyclic branches',BLUE,11,11)
 circle(ax,1.99,1.78,fill='white')
 card(ax,.53,.76,2.92,.64,r'Zero-shift pre-commitment  $\mathcal{E}_{\mathrm{keep}}$',fill='white',hs=10.5)
 arrow(ax,(3.76,3.02),(4.10,3.02),color='#A9DFBF',scale=26)
 frame(ax,4.18,.45,5.44,5.26,'Bilateral minimum-interference\ntiming allocator',fill=GOLD,dash=False,size=13)
 text(ax,6.9,4.53,r'$\min_{r+y=D}\;w_r r^2+w_y y^2$',16)
 text(ax,6.9,3.84,r'$r^*=\operatorname{clip}_{[a,b]}\!\left(\frac{w_yD}{w_r+w_y}\right)$',16)
 text(ax,6.9,3.28,r'$y^*=D-r^*$',14)
 # Spacetime construction with all labels in free margins.
 text(ax,6.9,2.72,'Advance the lead; gently yield the follower',10.5)
 ax.plot([4.85,8.94],[1.0,1.0],color='black',lw=1.15);ax.plot([4.85,4.85],[1.0,2.38],color='black',lw=1.15)
 ax.axhspan(1.68,1.85,xmin=5.0/14.5,xmax=8.85/14.5,fc='white',alpha=.65,zorder=0)
 ax.plot([5.12,6.52],[1.14,2.30],color='#008C82',lw=3)
 ax.plot([6.90,8.60],[1.14,2.30],color='#2985BB',lw=3)
 ax.plot([5.44,6.84],[1.14,2.30],color='#008C82',lw=1,ls='--')
 ax.plot([6.58,8.28],[1.14,2.30],color='#2985BB',lw=1,ls='--')
 text(ax,5.63,2.41,r'Lead: $r^*$',10.5);text(ax,8.25,2.41,r'Follower: $y^*$',10.5)
 text(ax,7.18,1.79,r'$h_c$',11,bold=True)
 text(ax,6.9,.72,'Time  ·  schematic rolling passage',10.5)
 arrow(ax,(9.68,3.02),(10.02,3.02),color='#F5CBA7',scale=26)
 frame(ax,10.10,.45,4.12,5.26,'Two-regime non-regression\nenvelope (NRCE)',fill=LAV,size=12)
 card(ax,10.33,3.68,3.66,1.17,'Regime 1 · upstream > 26 m','NCF overdue promotion\n'+r'$\tilde w_i=w_i(1+\gamma_{\mathrm{ncf}}\delta_i^{\mathrm{lat}})$',BLUE,11.5,11.5)
 arrow(ax,(12.16,3.62),(12.16,3.32))
 card(ax,10.33,1.72,3.66,1.54,'Regime 2 · proximal ≤ 26 m','Uncertified hold release\nStaging-pocket decoupling\nSwept-footprint guard',SAGE,11.5,11)
 arrow(ax,(12.16,1.66),(12.16,1.36),color='#A9DFBF')
 card(ax,10.33,.74,3.66,.56,r'Feasible target profiles $\mathbf{u}_t^{\mathrm{ICV}}$',fill=BLUE,hs=11.5)
 save(fig,3)

def fig4():
 fig,ax=canvas(14.5,6.2,'Causal-Trace Symbolic Synthesis & Exact-CRN Latent Tie-Breaking')
 frame(ax,.28,.49,6.52,5.04,'Offline CT-Eureka symbolic discovery',fill='#FFFDFC',size=13)
 card(ax,.53,4.05,2.36,.73,'Paired trajectories','Controlled / NonCoop-Rule',BLUE,11,10.5)
 arrow(ax,(2.95,4.42),(3.23,4.42),color='#F5CBA7')
 card(ax,3.30,4.05,3.24,.73,'Causal divergence tensor','Fork · Queue propagation · Gap cliff',PEACH,11,10.5)
 arrow(ax,(4.92,3.99),(4.92,3.68),color='#F5CBA7')
 card(ax,3.30,2.83,3.24,.79,'LLM symbolic generator','Bounded candidate expressions',LAV,11.5,11)
 arrow(ax,(3.24,3.23),(2.95,3.23),color='#F5CBA7')
 card(ax,.53,2.83,2.36,.79,'AST white-list &\nbounded-domain verifier',fill=SAGE,hs=11)
 arrow(ax,(1.71,2.77),(1.71,2.46),color='#A9DFBF')
 p=box(ax,.53,1.37,6.01,1.03,GOLD)
 text(ax,3.54,2.10,'Frozen symbolic operator',12,True,owner=p)
 text(ax,3.54,1.65,r'$f_{\mathrm{LLM}}(\mathbf{z}_{ij})\;\longrightarrow\;(w_r,w_y,\delta_{\mathrm{rec}})$',13,owner=p)
 text(ax,3.54,.88,'No online LLM calls · 0 ms runtime LLM cost',11)
 ax.plot([7.10,7.10],[.56,5.48],color=NAVY,lw=1.3,ls=(0,(5,4)))
 text(ax,7.1,5.65,'Offline / online',9.5)
 arrow(ax,(6.61,1.91),(7.51,1.91),color='#F5CBA7',scale=25)
 frame(ax,7.59,.49,6.63,5.04,'Online GPU-vectorized exact-CRN RSSM',fill='#FAFCFE',size=13)
 card(ax,7.84,4.05,2.62,.73,'Closed-loop posterior',r'RSSM $(h_t,z_t)$',BLUE,11,12)
 card(ax,10.83,4.05,3.14,.73,'Safe candidate actions',r'$\{a_0,a_1,\ldots\}$',SAGE,11,12)
 arrow(ax,(9.15,3.99),(9.15,3.68));arrow(ax,(12.40,3.99),(12.40,3.68))
 card(ax,7.84,2.83,6.13,.79,'jax.vmap · shared random key stream',r'$\xi_1,\ldots,\xi_K$ shared by every candidate and reference',PEACH,11.5,11.5)
 arrow(ax,(10.91,2.77),(10.91,2.48),color='#A9DFBF')
 p=box(ax,7.84,1.34,6.13,1.08,BLUE)
 text(ax,10.91,2.12,'Paired latent-value difference',11.5,True,owner=p)
 text(ax,10.91,1.66,r'$\widehat{\Delta V}(a,a_0)=\frac{1}{K}\sum_k[V(a;\xi_k)-V(a_0;\xi_k)]$',12,owner=p)
 # Cost fusion is given a separate full-width strip to preserve readable type.
 text(ax,10.91,.87,r'Exact self-comparison: $\Delta V(a_0,a_0)=0$',10.5)
 # The full fusion equation is below both stage frames, not squeezed into a card.
 circle(ax,.58,.22,r'$\oplus$',r=.13,fill=GOLD)
 text(ax,7.45,.22,r'Bounded cost fusion:  $C_{\mathrm{total}}(a)=C_{\mathrm{phys}}(a)+\beta\,\operatorname{clip}(-\widehat{\Delta V}/0.02,-3,3)$',11)
 save(fig,4)

METHODS=['NonCoop-Rule','VTL-Phase','Ours']
MC={'NonCoop-Rule':'#34495E','VTL-Phase':'#D78221','Ours':'#008F83'}
SPEEDMAP=LinearSegmentedColormap.from_list('moving_icv',['#1B6CA8','#009688'])

def body(v):
 # SUMO x,y denotes front-bumper center. Angle is clockwise from geographic north.
 theta=np.deg2rad(v['angle']);forward=np.array([np.sin(theta),np.cos(theta)])
 side=np.array([forward[1],-forward[0]]);front=np.array([v['x'],v['y']]);center=front-forward*v['length']/2
 pts=np.array([center+forward*a*v['length']/2+side*b*v['width']/2 for a,b in [(1,1),(1,-1),(-1,-1),(-1,1)]])
 return center,pts,forward,side

def projected_ttc(vehicles,horizon=10.):
 """First oriented-body contact under straight constant velocity, by swept SAT.
 This is a local diagnostic, not SUMO SSM TTC or a future-safety guarantee.
 None means no projected contact within horizon; it is never converted to a
 measured finite TTC. All pairs in the displayed window are considered.
 """
 best=None;pair=None
 for i,a in enumerate(vehicles):
  ca,pa,fa,sa=body(a)
  for b in vehicles[i+1:]:
   cb,pb,fb,sb=body(b);dv=fb*b['speed']-fa*a['speed'];lo=0.;hi=horizon
   for axis in [fa,sa,fb,sb]:
    aa=pa@axis;bb=pb@axis;velocity=float(dv@axis)
    lower=float(aa.min()-bb.max());upper=float(aa.max()-bb.min())
    if abs(velocity)<1e-10:
     if lower>0 or upper<0:hi=-1.;break
    else:
     x,y=lower/velocity,upper/velocity
     lo=max(lo,min(x,y));hi=min(hi,max(x,y))
     if lo>hi:break
   if 0<=lo<=hi and (best is None or lo<best):best=lo;pair=[a['veh_id'],b['veh_id']]
 return best,pair

def road(ax,extent=44,mini=False):
 """SUMO-derived pavement; presentation-only sidewalks and road paint."""
 from shapely.geometry import LineString, MultiPoint, Polygon as SPolygon, box as sbox
 from shapely.ops import unary_union
 center,poly,lanes,incoming=network()
 external=[l for l in lanes if not l['id'].startswith(':')]
 corridors=[LineString(l['points']-center).buffer(l['width']/2,cap_style=2,join_style=2) for l in external]
 pavement=unary_union(corridors+[SPolygon(poly-center)])
 def paint(g,fc,ec='none',lw=.5,z=1,alpha=1):
  gs=[g] if g.geom_type=='Polygon' else list(g.geoms)
  for part in gs:
   if part.geom_type=='Polygon':ax.add_patch(Polygon(np.array(part.exterior.coords),fc=fc,ec=ec,lw=lw,zorder=z,alpha=alpha))
 ax.set_facecolor('#F7F8F6')
 # Rounded corner planting sits entirely outside the road and curbside sidewalk.
 garden=sbox(-52,-44,52,44).intersection(pavement.buffer(11)).difference(pavement.buffer(5.3)).buffer(-.8).buffer(.8)
 paint(garden,'#D8EAD3',z=.6)
 paint(pavement.buffer(2.6,join_style=1),'#E6E9EC','#BAC2C9',.55,1)
 paint(pavement,'#4A5562','#2C3E50',.8,2)
 ax.add_patch(Polygon(poly-center,fc='#54606E',ec='none',zorder=3))
 groups={}
 for l in external:groups.setdefault(l['edge'],[]).append(l)
 for edge,ls in groups.items():
  ls=sorted(ls,key=lambda l:int(l['id'].rsplit('_',1)[1]))
  for l in ls[:-1]:
   g=LineString(l['points']-center).parallel_offset(l['width']/2,'left',join_style=2)
   if g.geom_type=='LineString':
    q=np.array(g.coords);ax.plot(q[:,0],q[:,1],color='white',lw=.65,ls=(0,(5,5)),alpha=.92,zorder=4)
  if not any(l['id'] in incoming for l in ls):continue
  l=ls[-1];median=LineString(l['points']-center).parallel_offset(l['width']/2,'left',join_style=2)
  for delta,side in [(.16,'left'),(.16,'right')]:
   g=median.parallel_offset(delta,side,join_style=2)
   if g.geom_type=='LineString':
    q=np.array(g.coords);ax.plot(q[:,0],q[:,1],color='#F1C40F',lw=1.1 if not mini else .5,zorder=5)
  for l in ls:
   pts=l['points']-center;end=pts[-1];d=pts[-1]-pts[-2];d/=np.linalg.norm(d);normal=np.array([-d[1],d[0]])
   stop=end-d*.55
   q=np.array([stop-normal*l['width']*.45,stop+normal*l['width']*.45]);ax.plot(q[:,0],q[:,1],color='white',lw=2 if not mini else .8,zorder=5)
   for off in np.arange(-l['width']/2+.25,l['width']/2,.85):
    c=end-d*4.0+normal*off
    points=[c+d*a+normal*b for a,b in [(-1.4,-.22),(1.4,-.22),(1.4,.22),(-1.4,.22)]]
    ax.add_patch(Polygon(points,fc='white',ec='none',alpha=.93,zorder=5))
   # Directional paint is built from vector strokes, following the lane heading.
   p=end-d*13.0
   ax.plot([p[0]-d[0]*1.4,p[0]+d[0]*1.2],[p[1]-d[1]*1.4,p[1]+d[1]*1.2],color='white',lw=.85,zorder=5)
   tip=p+d*1.8
   ax.add_patch(Polygon([tip,p+d*.5+normal*.58,p+d*.5-normal*.58],fc='white',ec='none',zorder=5))
   if (l is ls[-1] or l is ls[0]) and len(ls)>1:
    turn_normal=normal if l is ls[-1] else -normal
    a=p-d*.4;b=a+turn_normal*1.15
    ax.plot([a[0],b[0]],[a[1],b[1]],color='white',lw=.85,zorder=5)
    ax.add_patch(Polygon([b+turn_normal*.5,b-turn_normal*.3+d*.5,b-turn_normal*.3-d*.5],fc='white',ec='none',zorder=5))
 zones=json.loads((ROOT/'data/metadata/junction_82_conflict_zones.json').read_text())
 points=[(p['x'],p['y']) for z in zones['zones'] for p in z['geometry_evidence']['crossing_points']]
 hull=MultiPoint(points).convex_hull
 ax.add_patch(Polygon(np.array(hull.exterior.coords)-center,fc='#FFE6AD',alpha=.16,ec='#F4D69B',lw=.7,zorder=5))
 ax.set(xlim=(-extent,extent),ylim=(-extent if mini else -36,extent if mini else 36),aspect='equal');ax.set_xticks([]);ax.set_yticks([])
 for sp in ax.spines.values():sp.set_visible(False)
 return center

def draw_vehicle(ax,v,center,ours=False):
 c,_,f,s=body(v);c=c-center
 stopped=v['speed']<.5
 color='#D32F2F' if stopped else ('#E67E22' if not v['is_icv'] else SPEEDMAP(min(v['speed']/13.89,1)))
 if stopped:ax.add_patch(Circle(c,3.0,fc='#D32F2F',ec='#FF6868',alpha=.23,lw=1.8,zorder=7))
 trans=Affine2D().rotate_deg(-v['angle']).translate(*c)+ax.transData
 length=v['length'];width=1.85  # requested display width; TTC retains the recorded 1.80 m
 ax.add_patch(FancyBboxPatch((-width/2+.22,-length/2-.25),width,length,boxstyle='round,pad=0,rounding_size=.38',transform=trans,fc='#17202A',ec='none',alpha=.23,zorder=8))
 ax.add_patch(FancyBboxPatch((-width/2,-length/2),width,length,boxstyle='round,pad=0,rounding_size=.38',transform=trans,fc=color,ec='#152A39',lw=.55,zorder=9))
 ax.add_patch(Polygon([[-width*.39,length*.29],[width*.39,length*.29],[width*.32,length*.06],[-width*.32,length*.06]],transform=trans,fc='#183344',ec='#AEC6D1',lw=.28,zorder=10))
 ax.add_patch(Polygon([[-width*.31,-length*.20],[width*.31,-length*.20],[width*.37,-length*.34],[-width*.37,-length*.34]],transform=trans,fc='#244558',ec='#AEC6D1',lw=.25,zorder=10))
 for x in [-width*.34,width*.34]:
  ax.add_patch(Rectangle((x-width*.10,length*.40),width*.20,length*.06,transform=trans,fc='#FFF2CA',ec='none',zorder=11))
  ax.add_patch(Rectangle((x-width*.08,-length*.46),width*.16,length*.045,transform=trans,fc='#A71321',ec='none',zorder=11))
 if not v['is_icv'] and stopped:
  # Amber roof badge preserves HDV identity when stopped-red takes precedence.
  ax.add_patch(Rectangle((-width*.27,-length*.10),width*.54,length*.12,transform=trans,fc='#E67E22',ec='none',zorder=11))

SHOWTRACE=ROOT/'.runtime_tmp/showcase_traces_v4'
START,END=542.4,554.4

def showcase_data():
 center,_,_,_=network();half=np.array([44.,36.]);data={};snapshots=[543.,546.,549.,552.];summaries={};full={}
 for m in METHODS:
  audit=json.loads((SHOWTRACE/(m+'_audit.json')).read_text());assert audit['all_logged_frames_match_official'];assert sha(SHOWTRACE/(m+'.jsonl'))==audit['replay_sha256']
  frames=[json.loads(l) for l in (SHOWTRACE/(m+'.jsonl')).read_text().splitlines()];full[m]=frames;series=[]
  for f in frames:
   if f['time']<START-1e-6:continue
   local=[v for v in f['vehicles'] if np.all(np.abs(body(v)[0]-center)<=half)]
   # Metrics use identical 45 m radial scope, using recorded SUMO front position.
   near=[v for v in f['vehicles'] if np.linalg.norm(np.array([v['x'],v['y']])-center)<=45]
   inside=[v for v in near if v['inside']]
   queue=[v for v in near if not v['inside'] and v['distance_to_stop_line'] is not None and v['distance_to_stop_line']>=0 and v['speed']<.5]
   ttc,pair=projected_ttc(near)
   series.append(dict(time=f['time'],vehicle_count=len(near),visible_vehicle_count=len(local),icv_count=sum(v['is_icv'] for v in local),hdv_count=sum(not v['is_icv'] for v in local),queue_count=len(queue),visible_queue_count=sum(v in local for v in queue),queue_vehicle_ids=[v['veh_id'] for v in queue],junction_vehicle_count=len(inside),junction_mean_speed_mps=float(np.mean([v['speed'] for v in inside])) if inside else None,approach_junction_mean_speed_mps=float(np.mean([v['speed'] for v in near])) if near else None,min_projected_body_ttc_s=ttc,ttc_pair=pair,vehicles=local,metric_vehicles=near))
  data[m]=series;ttcs=[f['min_projected_body_ttc_s'] for f in series if f['min_projected_body_ttc_s'] is not None]
  pooled=[v['speed'] for f in series for v in f['metric_vehicles'] if v['inside']]
  events=[]
  for conflict in ET.parse(Path(audit['source'])/'ssm.xml').iter('conflict'):
   for metric,threshold in [('minTTC',1.5),('minPET',1.)]:
    e=conflict.find(metric)
    if e is not None and e.get('value')!='NA' and START<=float(e.get('time'))<=END and float(e.get('value'))<threshold:events.append(dict(metric=metric,**e.attrib,ego=conflict.get('ego'),foe=conflict.get('foe')))
  transitions=[];previous={}
  for f in frames:
   if not START<=f['time']<=END:continue
   for v in f['vehicles']:
    if previous.get(v['veh_id']) and not v['inside']:transitions.append(dict(time=f['time'],vehicle_id=v['veh_id']))
    previous[v['veh_id']]=v['inside']
  clean=lambda f:{k:v for k,v in f.items() if k not in ['vehicles','metric_vehicles']}
  summaries[m]=dict(snapshots=[clean(f) for f in series if any(abs(f['time']-t)<.01 for t in snapshots)],window_mean_queue_count=float(np.mean([f['queue_count'] for f in series])),window_peak_queue_count=max(f['queue_count'] for f in series),window_mean_approach_junction_speed_mps=float(np.nanmean([f['approach_junction_mean_speed_mps'] if f['approach_junction_mean_speed_mps'] is not None else np.nan for f in series])),junction_vehicle_frame_weighted_speed_mps=float(np.mean(pooled)) if pooled else None,minimum_finite_projected_body_ttc_s=min(ttcs) if ttcs else None,ttc_below_1p5_frame_count=sum(t<1.5 for t in ttcs),no_projected_contact_frame_count=sum(f['min_projected_body_ttc_s'] is None for f in series),empty_junction_frame_count=sum(f['junction_vehicle_count']==0 for f in series),multi_vehicle_junction_frame_count=sum(f['junction_vehicle_count']>=2 for f in series),official_ssm_critical_records=events,junction_exit_count=len(transitions),junction_exit_events=transitions,multi_approach_junction_frames=sum(len({v['veh_id'].split('_')[-2] for v in f['metric_vehicles'] if v['inside']})>=2 for f in series),replay_audit=audit)
 facts=dict(scenario=dict(junction_id='82',flow_veh_h=1400,icv_penetration=.6,seed=73,step_seconds=.2),window_seconds=[START,END],snapshot_times_seconds=snapshots,selection='Four evenly spaced snapshots at 543/546/549/552 s lie within the complete 542.4–554.4 s telemetry window; the final slowdown remains visible in telemetry. Outcome-selected illustrative window, not an unbiased performance estimate. Scan all 36 registered scenarios, 12/14.4/15.6 s windows on a 0.6 s grid; prioritize 1200/1400 veh/h and p=.6/.8. Screen local queue, mean speed and lane-tangent TTC; select mixed case with native queue >=4, Ours <=1, native official critical SSM TTC, and no Ours projected critical frame. Exact replay headings replace screening approximations for every reported TTC. All official matrix plots retain every scenario.',geometry=dict(network_path=str(ROOT/'data/sumo/chongqing_full.net.xml'),network_sha256=sha(ROOT/'data/sumo/chongqing_full.net.xml'),center_xy_m=center.tolist(),half_extents_xy_m=half.tolist(),metric_radius_m=45,display_sprite_dimensions_m=[5.0,1.85],recorded_body_dimensions_m=[5.0,1.8],dimension_note='Sprites use the requested 1.85 m display width; TTC and body-center coordinates use the actual recorded 1.80 m width and 5.0 m length.',position_convention='SUMO front bumper center; body center shifted back by length/2; angle clockwise from north',cartography='Road pavement, lane headings and junction polygon from SUMO. Sidewalks, plantings, crosswalks, medians and directional paint are illustrative cartographic overlays, not asserted surveyed features.'),limitations=['Ours has a brief final slowdown; its instantaneous mean speed is not higher at every frame.', 'Ours and NonCoop each record seven junction exits in this selected window; no superior raw exit-count claim is made.', 'Projected TTC is a straight-motion diagnostic; lack of projected contact is not proof of future safety.'],definitions=dict(queue='All approaching HDVs and ICVs within radial 45 m (SUMO front position), speed <0.5 m/s, outside junction and nonnegative distance to stop line; radial telemetry can include cars outside the +/-44 x +/-36 m crop. No cars filtered by identity.',mean_speed='Framewise arithmetic mean of ALL vehicles within radial 45 m. Empty frames are null/gaps, never fabricated zeros. Window mean gives equal weight to occupied frames.',junction_speed='Vehicle-frame-weighted mean over the original inside_target_junction flag within radial 45 m.',ttc='Earliest rectangular-body contact with current replay headings and constant velocities, continuous separating-axis intervals, all pairs within radial 45 m; 10 s horizon. Null = no projected contact, displayed at 10+. Offline straight-motion surrogate, NOT SUMO SSM TTC and not a curved-path safety certificate.',trails='Observed preceding 1.8 s, sampled every 0.2 s, tapered in width and opacity.',color='Stopped red takes precedence for all types; stopped HDV has an amber roof badge. Moving HDV amber; moving ICV cobalt-to-teal.',scope='Selected local illustration only; no overall acceptance claim. VTL retains the registered full-horizon diagnostic configuration and all physical guards.'),methods=summaries,telemetry={m:[{k:v for k,v in f.items() if k not in ['vehicles','metric_vehicles']} for f in fs] for m,fs in data.items()})
 return data,full,facts

def fig7():
 data,full,facts=showcase_data();FACTS.update(facts)
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','Nimbus Roman'],'mathtext.fontset':'stix'})
 W,H=18,16.2;fig=plt.figure(figsize=(W,H));center=np.array(facts['geometry']['center_xy_m'])
 fig.text(.5,15.82/H,'Junction 82 · Synchronized Control on Identical Frozen Demand',ha='center',fontsize=16,fontweight='bold')
 fig.text(.5,15.45/H,'1400 veh/h  ·  60% ICV / 40% HDV  ·  seed 73  ·  selected 12 s window: 542.4–554.4 s',ha='center',fontsize=12)
 handles=[Line2D([],[],ls='',marker='s',color='#1B6CA8',label='ICV · moving (≥ 0.5 m/s)'),Line2D([],[],ls='',marker='s',color='#E67E22',label='HDV · statutory autonomy'),Line2D([],[],ls='',marker='s',color='#D32F2F',label='Stopped / queuing (< 0.5 m/s)'),Line2D([],[],color='#009688',lw=3,label='Observed 1.8 s trail')]
 fig.legend(handles=handles,loc='center',bbox_to_anchor=(.52,15.05/H),ncol=4,columnspacing=1.9)
 xs=[1.25,5.4,9.55,13.7];ys=[11.10,7.50,3.90];w=3.95;h=w*72/88
 for i,t in enumerate(facts['snapshot_times_seconds']):fig.text((xs[i]+w/2)/W,14.55/H,f'$t_{i+1}$ = {t:.1f} s',ha='center',fontsize=13,fontweight='bold')
 for row,m in enumerate(METHODS):
  y=ys[row];fig.text(.45/W,(y+h/2)/H,['(a) NonCoop-Rule','(b) VTL-Phase','(c) Ours (H-CPDAG)'][row],rotation=90,ha='center',va='center',fontsize=13,fontweight='bold')
  for col,t in enumerate(facts['snapshot_times_seconds']):
   ax=fig.add_axes([xs[col]/W,y/H,w/W,h/H]);road(ax)
   f=min(data[m],key=lambda f:abs(f['time']-t))
   for v in f['vehicles']:
    if v['speed']>=.5:
     hist=[]
     for prev in full[m]:
      if t-1.80001<=prev['time']<=t+.00001:
       vv=next((z for z in prev['vehicles'] if z['veh_id']==v['veh_id']),None)
       if vv is not None:hist.append(body(vv)[0]-center)
     if len(hist)>1:
      q=np.array(hist);color='#E67E22' if not v['is_icv'] else SPEEDMAP(min(v['speed']/13.89,1))
      for k in range(len(q)-1):
       frac=(k+1)/(len(q)-1);ax.plot(q[k:k+2,0],q[k:k+2,1],color=color,lw=.4+2.3*frac,alpha=.1+.45*frac,zorder=6,solid_capstyle='round')
    draw_vehicle(ax,v,center,m=='Ours')
   mean=f['approach_junction_mean_speed_mps'];sp=f'{mean:.1f}' if mean is not None else 'n/a'
   fig.text((xs[col]+w/2)/W,(y-.19)/H,f"Queue: {f['queue_count']} veh  |  Mean speed: {sp} m/s",fontsize=11,ha='center')
 # Queue/mean-speed strips explicitly use the radial scope, not a hidden enlarged map crop.
 fig.text(.5,3.37/H,'Metrics: all vehicles within 45 m; map crop: ±44 m × ±36 m.  TTC: constant-velocity body projection.',ha='center',fontsize=11)
 fig.legend(handles=[Line2D([],[],color=MC[m],lw=2.3,ls=['-','--','-'][i],label=m if m!='Ours' else 'Ours (H-CPDAG)') for i,m in enumerate(METHODS)],loc='center',bbox_to_anchor=(.57,3.08/H),ncol=3,columnspacing=3)
 axes=[]
 for y,label in [(2.26,'Approaching queue\n(veh)'),(1.36,'Approach & junction\nmean speed (m/s)'),(.46,'Min projected body\nTTC (s)')]:
  a=fig.add_axes([2.65/W,y/H,14.8/W,.64/H]);axes.append(a)
  a.set_xlim(START-.12,END+.12);a.set_ylabel(label,labelpad=13,rotation=0,ha='right',va='center')
  a.spines[['top','right']].set_visible(False);a.grid(axis='y',ls='--',color='#E0E0E0',lw=.65)
  for t in facts['snapshot_times_seconds']:a.axvline(t,color='#B7C0C5',lw=.8,ls=':',zorder=0)
  a.set_xticks(np.arange(START,END+.1,2));a.tick_params(pad=3)
 for m in METHODS:
  fs=data[m];ts=[f['time'] for f in fs];kw=dict(color=MC[m],lw=2.1,ls='--' if m=='VTL-Phase' else '-')
  axes[0].step(ts,[f['queue_count'] for f in fs],where='post',**kw)
  axes[1].plot(ts,[np.nan if f['approach_junction_mean_speed_mps'] is None else f['approach_junction_mean_speed_mps'] for f in fs],**kw)
  axes[2].plot(ts,[10 if f['min_projected_body_ttc_s'] is None else f['min_projected_body_ttc_s'] for f in fs],**kw)
 axes[0].set_ylim(-1,42);axes[0].set_yticks([0,20,40])
 axes[1].set_ylim(-.5,15.5);axes[1].set_yticks([0,7,14])
 axes[2].set_ylim(-.4,10.7);axes[2].set_yticks([0,5,10],['0','5','10+']);axes[2].axhline(1.5,color='#D32F2F',ls='--',lw=1.1)
 # Reference text outside data region to avoid covering a measured TTC trajectory.
 fig.text(2.65/W,.19/H,'1.5 s critical reference: dashed red     |     10+: no projected contact within 10 s',fontsize=11,va='top')
 axes[0].tick_params(labelbottom=False);axes[1].tick_params(labelbottom=False)
 axes[2].set_xlabel('Physical time (s)',labelpad=3)
 # Put xlabel at the right to keep the single-line diagnostic key separate.
 axes[2].xaxis.set_label_coords(.93,-.44)
 save(fig,7)
 for dest in [OUT,QA]:(dest/'fig7_showcase_facts.json').write_text(json.dumps(facts,indent=2,allow_nan=False)+'\n')

QUANT={5:2,6:4,8:3,9:7,10:5,11:6,12:8}
def quantitative(n):
 old=QUANT[n];original=v2.save
 def redirected(fig,unused):save(fig,n)
 v2.save=redirected
 # Preserve all v2 rendering and quantitative definitions, including censored VTL.
 plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','Nimbus Roman'],'mathtext.fontset':'stix'})
 try:getattr(v2,'fig'+str(old))()
 finally:v2.save=original

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--only',nargs='+',type=int,default=list(range(1,13)),choices=range(1,13));p.add_argument('--copy',action='store_true');a=p.parse_args()
 for n in a.only:
  if n in QUANT:quantitative(n)
  else:globals()['fig'+str(n)]()
 prior=QA/'render_manifest.json';manifest=json.loads(prior.read_text()) if prior.exists() else {}
 manifest.setdefault('layout_checks',{}).update(AUDIT)
 manifest.setdefault('style_checks',{}).update(STYLE_AUDIT)
 manifest.setdefault('inputs_sha256',{}).update(v2.INPUTS)
 manifest.setdefault('quantitative_derived',{}).update(v2.DERIVED)
 manifest['showcase_inputs_sha256']={str(p.relative_to(ROOT)):sha(p) for p in list(SHOWTRACE.glob('*.jsonl'))+list(SHOWTRACE.glob('*_audit.json'))}
 manifest.update(builder_sha256=sha(__file__),extractor_sha256=sha(ROOT/'scripts/extract_trc_showcase.py'),quantitative_v2_builder_sha256=sha(ROOT/'scripts/build_trc_figures_v2.py'),figure_names=NAMES,outputs={})
 for name in NAMES:
  for ext in ['png','pdf']:
   path=OUT/(name+'.'+ext)
   if path.exists():manifest['outputs'][path.name]=dict(sha256=sha(path),bytes=path.stat().st_size)
 prior.write_text(json.dumps(manifest,indent=2)+'\n')
 (OUT/'trc_figures_v4_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 if any(any(v.values()) for v in AUDIT.values()):raise RuntimeError('Layout QA failed; inspect render_manifest.json and fix before syncing')
 if a.copy:
  from scripts.verify_trc_figures_v4 import verify
  verify(sync=True)
if __name__=='__main__':main()
