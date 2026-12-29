#!/usr/bin/env python3
"""Native TRC v6 vector figures. Never runs simulations or modifies evidence.

Measured series use frozen Stage 10 runs, audited Stage 9 caches, and exact Stage 10 replay.
Architectural schematics and cartographic furniture are explicitly illustrative.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, shutil, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
QA=ROOT/'.runtime_tmp/trc_figures_v6';QA.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(QA/'mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle,Polygon,Circle,Arc,Patch
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, Bbox
from matplotlib.colors import LinearSegmentedColormap,to_hex
from matplotlib.ticker import FixedLocator,FuncFormatter,NullLocator,MaxNLocator
OUT=ROOT/'paper_trc/figures'
BRAIN=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1')
DEST=BRAIN/'scratch/trc_paper/figures'
E=ROOT/'stage10_evidence';TRACE=ROOT/'stage10_evidence/replay_traces_selected'
NAMES=['fig1_framework_overview','fig2_module_dual_conformal_wm','fig3_module_cpdag_nrce','fig4_module_cteureka_crn','fig5_sota_penetration_curves','fig6_safety_and_rolling_interweaving','fig7_qualitative_control_showcase','fig8_spacetime_passby_trajectories','fig9_rl_training_and_llm_evolution','fig10_hdv_externality_and_tail_cdf','fig11_ablation_study','fig12_computational_latency']
METHODS=['NonCoop-Rule','VTL-Phase','VP-DFST','FCFS-AIM','CGC-Statutory','PPO','MAPPO','SAC','DreamerV3-Actor','Ours']
C=dict(zip(METHODS,['#1E293B','#D97706','#7E22CE','#0F766E','#2563EB','#16A34A','#0284C7','#CA8A04','#64748B','#C81D25']))
LS=dict(zip(METHODS,['-','--','-.','--','-','--','-.',':',':','-']))
MK=dict(zip(METHODS,['s','D','v','^','>','d','X','P','<','o']))
LW=dict(zip(METHODS,[1.9,1.8,1.7,1.8,1.7,1.65,1.65,1.8,1.7,2.5]))
NAVY='#1F3A60';BLUE='#DCEAF7';PEACH='#FCE4D6';SAGE='#E2F0D9';GOLD='#FFF2CC';LAV='#EDE7F6'
PENS=[.1,.2,.4,.6,.8,1.];FLOWS=[800,1200,1400]
INPUTS={};AUDIT={};PAYLOAD={};NO_EXPORT=False
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','Nimbus Roman'],'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'font.size':11,'text.color':'#000000','axes.labelcolor':'#000000','axes.edgecolor':'#000000','axes.labelsize':12,'axes.labelweight':'bold','axes.titlesize':12,'axes.titleweight':'bold','xtick.color':'#000000','ytick.color':'#000000','xtick.labelsize':10.5,'ytick.labelsize':10.5,'legend.fontsize':10.5,'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':1.,'axes.unicode_minus':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
 p=Path(p).resolve();p.relative_to(ROOT) # Reject external evidence paths.
 INPUTS[str(p.relative_to(ROOT))]=sha(p);return p
def read(p):return json.loads(track(p).read_text())
DATA=read(E/'trc_master_results.json')

assert DATA['complete'] and not DATA['missing']
SC=DATA['scenarios'];T=DATA['tables']
def records(m,flow=None,pen=None):return [r for r in SC[m] if (flow is None or r['case'][0]==flow) and (pen is None or r['case'][1]==pen)]
def weighted(rs,metric,group='ICV'):
 n=sum(r['groups'][group]['n'] for r in rs)
 return sum(r['groups'][group][metric]*r['groups'][group]['n'] if metric.endswith('_delta') else r['groups'][group][metric+'_sum'] for r in rs if r['groups'][group]['n'])/n
def total(rs,k):return sum(r[k] for r in rs)
def label(m):return 'Ours (H-CPDAG)' if m=='Ours' else m

def style(ax,axis='both'):
 ax._quantitative=True
 for sp in ax.spines.values():sp.set(visible=True,color='#000000',linewidth=1.)
 ax.tick_params(which='both',direction='in',top=True,right=True,bottom=True,left=True,width=.9,length=4,pad=5)
 ax.set_axisbelow(True);ax.grid(axis=axis,color='#DCE3EA',lw=.55,ls='--',zorder=0)
def title(ax,s):ax.set_title(s,loc='left',pad=12)
def legend_style(leg):
 leg.get_frame().set(facecolor='white',edgecolor='#CBD5E1',alpha=.95,linewidth=.75)
 return leg
def handles(methods=METHODS):return [Line2D([],[],color=C[m],ls=LS[m],marker=MK[m],lw=LW[m],label=label(m)) for m in methods]
def legend(fig,methods=METHODS,y=.995,ncol=5,extra=None):return legend_style(fig.legend(handles=handles(methods)+(extra or []),loc='upper center',bbox_to_anchor=(.5,y),ncol=ncol,columnspacing=1.7,handlelength=2.6,labelspacing=.7,frameon=True))
def note(ax,s,xy=(.03,.97),size=10.5,ha='left',va='top',bold=False):
 return ax.text(*xy,s,transform=ax.transAxes,fontsize=size,ha=ha,va=va,color='#000000',weight='bold' if bold else 'normal',zorder=30,bbox=dict(boxstyle='round,pad=.3',fc='white',ec='#CBD5E1',lw=.75,alpha=.97))
def curve(ax,m,x,y,markers=True):
 return ax.plot(x,y,color=C[m],ls=LS[m],marker=MK[m] if markers else None,ms=4.3,lw=LW[m],label=label(m),zorder=10 if m=='Ours' else 3)
def focused(ax,axis,knee,upper,fraction=.74,lower=0,ticks=None):
 span=knee-lower;logspan=np.log(upper/knee)
 def forward(x):
  x=np.asarray(x,float);return np.where(x<=knee,(x-lower)/span*fraction,fraction+(1-fraction)*np.log(np.maximum(x,knee)/knee)/logspan)
 def inverse(y):
  y=np.asarray(y,float);return np.where(y<=fraction,lower+y/fraction*span,knee*np.exp((y-fraction)/(1-fraction)*logspan))
 getattr(ax,'set_'+axis+'scale')('function',functions=(forward,inverse));getattr(ax,'set_'+axis+'lim')(lower,upper)
 a=ax.xaxis if axis=='x' else ax.yaxis;a.set_major_locator(FixedLocator(ticks or [lower,knee,upper]));a.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
def text(ax,x,y,s,size=11,bold=False,ha='center',va='center',**kw):return ax.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',color=kw.pop('color','#000000'),ha=ha,va=va,linespacing=1.28,**kw)
def box(ax,x,y,w,h,fill='white',dash=False,lw=1.2):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.08',fc=fill,ec=NAVY,lw=lw,ls=(0,(5,3)) if dash else '-',zorder=1);ax.add_patch(p);return p
def frame(ax,x,y,w,h,head,fill='#F8FAFC',dash=True):
 p=box(ax,x,y,w,h,fill,dash);text(ax,x+.16,y+h-.16,head,12,True,ha='left',va='top');return p
def card(ax,x,y,w,h,head,body='',fill=BLUE,hs=11.5,bs=10.5):
 p=box(ax,x,y,w,h,fill)
 if body:
  text(ax,x+w/2,y+h-.15,head,hs,True,va='top');text(ax,x+w/2,y+(h-.30)/2,body,bs)
 else:text(ax,x+w/2,y+h/2,head,hs,True)
 return p
def arrow(ax,a,b,color='#AFCDE5',scale=15):
 p=FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=scale,lw=1.3,color=NAVY,zorder=2);ax.add_patch(p);return p
def canvas(w,h):
 fig=plt.figure(figsize=(w,h));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,w),ylim=(0,h));ax.axis('off');return fig,ax

def visible_text(fig):
 renderer=fig.canvas.get_renderer();out=[]
 for t in fig.findobj(Text):
  if not(t.get_visible() and t.get_text()):continue
  # Matplotlib keeps out-of-limits tick artists. They are not painted.
  skip=False
  for ax in fig.axes:
   for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
    for tk in axis.get_major_ticks()+axis.get_minor_ticks():
     if t in (tk.label1,tk.label2) and not min(lim)-1e-8<=tk.get_loc()<=max(lim)+1e-8:skip=True
  if skip:continue
  bb=Text.get_window_extent(t,renderer)
  if bb.width and bb.height:out.append((t,bb))
 return out

def save(fig,n):
 # Minimum source-font size and physical canvas width are audited after styling.
 if fig.get_figwidth()>13.:fig.set_size_inches(13.,fig.get_figheight(),forward=True)
 for t in fig.findobj(Text):
  t.set_fontsize(max(11.5 if n==7 else 11.,t.get_fontsize()))
  t.set_fontfamily('serif')
 for ax in fig.axes:
  if getattr(ax,'_quantitative',False):
   ax.xaxis.label.set_fontsize(12.5);ax.yaxis.label.set_fontsize(12.5)
   ax.xaxis.label.set_weight('bold');ax.yaxis.label.set_weight('bold')
   ax.tick_params(labelsize=11.5 if n==7 else 11.)
 fig.set_dpi(150);fig.canvas.draw();texts=visible_text(fig);overflow=[];collisions=[];style_errors=[];median_hits=[]
 for i,(t,bb) in enumerate(texts):
  if bb.x0<-.5 or bb.y0<-.5 or bb.x1>fig.bbox.width+.5 or bb.y1>fig.bbox.height+.5:overflow.append(t.get_text())
  for u,ub in texts[i+1:]:
   if min(bb.x1,ub.x1)-max(bb.x0,ub.x0)>1 and min(bb.y1,ub.y1)-max(bb.y0,ub.y0)>1:collisions.append([t.get_text(),u.get_text()])
  color=to_hex(t.get_color())
  if color!='#000000' and not(color=='#ffffff' and getattr(t,'_module_badge',False)) and not(color=='#b91c1c' and 'threshold' in t.get_text().lower()):style_errors.append(t.get_text()+': '+color)
 for ax in fig.axes:
  if getattr(ax,'_quantitative',False):
   for k,sp in ax.spines.items():
    if not sp.get_visible() or to_hex(sp.get_edgecolor()) not in ('#000000','#111111') or not .95<=sp.get_linewidth()<=1.05:style_errors.append('spine '+k)
 for t in getattr(fig,'_median_labels',[]):
  bb=t.get_window_extent(fig.canvas.get_renderer()).padded(2)
  for artist in getattr(fig,'_box_artists',[]):
   path=artist.get_path().transformed(artist.get_transform())
   if path.intersects_bbox(bb,filled=isinstance(artist,Patch)):median_hits.append(t.get_text())
 AUDIT[NAMES[n-1]]=dict(canvas_overflows=overflow,text_collisions=collisions,style_errors=style_errors,median_artist_collisions=median_hits,quantitative_axes=sum(getattr(a,'_quantitative',False) for a in fig.axes),figsize=list(fig.get_size_inches()),minimum_font_pt=min(t.get_fontsize() for t,bb in texts),forbidden_text=[t.get_text() for t in fig.findobj(Text) if any(w in t.get_text().lower() for w in ('gpu','cuda','vmap','rtx','v100'))],central_polygon_overlay=any(getattr(p,'_central_overlay',False) for ax in fig.axes for p in ax.patches) if n==7 else None,uniform_pavement_tiles=sum(getattr(ax,'_uniform_pavement',False) for ax in fig.axes))
 if not NO_EXPORT:
  fig.savefig(OUT/(NAMES[n-1]+'.png'),dpi=300)
  fig.savefig(OUT/(NAMES[n-1]+'.pdf'),metadata={'Creator':'Native TRC v6 evidence renderer','CreationDate':None,'ModDate':None})
 plt.close(fig);print(NAMES[n-1],json.dumps(AUDIT[NAMES[n-1]]),flush=True)

def fig5():
 fig,axs=plt.subplots(3,3,figsize=(13.8,9.8));fig.subplots_adjust(left=.075,right=.982,top=.85,bottom=.075,hspace=.42,wspace=.24)
 legend(fig)
 # Ten methods occupy precisely two rows; collision key has its own compact frame.
 star=Line2D([],[],marker='*',ms=10,mfc='#FBBF24',mec='black',ls='',label='Scenario with ICV collision')
 legend_style(fig.legend(handles=[star],loc='upper center',bbox_to_anchor=(.5,.925),frameon=True))
 payload={}
 for col,flow in enumerate(FLOWS):
  for row,metric in enumerate(['waiting_time','time_loss','critical_conflicts']):
   ax=axs[row,col];style(ax);payload[f'{flow}/{metric}']={}
   for m in METHODS:
    rs=[records(m,flow,p) for p in PENS];vals=[weighted(r,metric) if row<2 else total(r,metric) for r in rs]
    payload[f'{flow}/{metric}'][m]=vals;curve(ax,m,np.array(PENS)*100,vals)
    if row==2:
     for p,y,r in zip(PENS,vals,rs):
      if total(r,'icv_collisions'):ax.scatter(p*100,y,s=85,marker='*',fc='#FBBF24',ec='black',lw=.65,zorder=15,clip_on=False)
   ax.set_xlim(7,104);ax.set_xticks([10,20,40,60,80,100])
   if row<2:
    knee=2.5 if row==0 else 4.5;focused(ax,'y',knee,400,ticks=[0,1,2,10,100,400] if row==0 else [0,1,2,3,4,20,100,400])
    ax.axhline(knee,c='#64748B',ls='--',lw=.75)
    for x in [0,1]:
     for d in [-.006,.006]:ax.plot([x-.009,x+.009],[.74-.012+d,.74+.012+d],transform=ax.transAxes,c='black',lw=.7,clip_on=False)
   else:
    ymax=max(15,max(total(records(m,flow,p),'critical_conflicts') for m in METHODS for p in PENS)*1.12);ax.set_ylim(0,ymax);ax.set_xlabel('ICV penetration (%)')
   if col==0:ax.set_ylabel(['Mean ICV waiting time (s)','Mean ICV time loss (s)','Critical conflicts (count)'][row])
   title(ax,f'({chr(97+row*3+col)}) '+['Low','Medium-high','Saturated'][col]+f' demand ({flow} veh/h)')
  v=weighted(records('Ours',flow,1),'waiting_time');note(axs[0,col],f'100% ICV\nOurs: {v:.3f} s',xy=(.63,.69),size=10,bold=True)
 PAYLOAD['fig5']=payload;save(fig,5)

def fig6():
 fig=plt.figure(figsize=(13.0,5.0));gs=fig.add_gridspec(1,3,left=.06,right=.985,top=.88,bottom=.15,width_ratios=[1.34,.96,1.02],wspace=.55)
 ax,bx,cx=[fig.add_subplot(gs[0,i]) for i in range(3)]
 non_vtl=[m for m in METHODS if m!='VTL-Phase']
 xmax=max(14.,max(T[m]['Overall']['ICV']['time_loss'] for m in non_vtl)*1.15)
 xmin=1.22
 focused(ax,'x',3.5,xmax,.68,xmin,[1.5,2.0,2.5,3.5,20,75])
 ymax=154;ymin=20
 ax.set_ylim(ymin,ymax)
 ox=T['Ours']['Overall']['ICV']['time_loss'];oy=T['Ours']['Overall']['critical_conflicts']
 ax.fill_between([xmin,2.02],ymin,54,color='#ECFDF5',zorder=0)
 left_order=['Ours','DreamerV3-Actor','SAC','CGC-Statutory','MAPPO','PPO']
 left_ys=[29,46,63,80,97,114]
 right_order=['FCFS-AIM','VP-DFST','NonCoop-Rule']
 right_ys=[34,80,128]
 for m in non_vtl:
  r=T[m]['Overall'];x=r['ICV']['time_loss'];y=r['critical_conflicts'];col=r['icv_collisions']
  ax.scatter(x,y,s=42+col*4,c=C[m],marker=MK[m],ec='black',lw=.6,zorder=15 if m=='Ours' else 12)
 for m,ty in zip(left_order,left_ys):
  r=T[m]['Overall'];x=r['ICV']['time_loss'];y=r['critical_conflicts'];col=r['icv_collisions']
  txt=f"{'Ours' if m=='Ours' else m} ({col} col.)"
  ax.annotate(txt,(x,y),xytext=(1.27,ty),ha='left',va='center',fontsize=11,weight='bold' if m=='Ours' else 'normal',arrowprops=dict(arrowstyle='-',color=C[m],lw=.75),zorder=20)
 for m,ty in zip(right_order,right_ys):
  r=T[m]['Overall'];x=r['ICV']['time_loss'];y=r['critical_conflicts'];col=r['icv_collisions']
  txt=f"{m} ({col} col.)"
  ax.annotate(txt,(x,y),xytext=(xmax*.96,ty),ha='right',va='center',fontsize=11,arrowprops=dict(arrowstyle='-',color=C[m],lw=.75),zorder=20)
 v=T['VTL-Phase']['Overall'];note(ax,f"Off-scale: VTL-Phase ({v['ICV']['time_loss']:.1f} s, {v['icv_collisions']} col.)",(.025,.975),size=11)
 ax.set(xlabel='Mean ICV time loss (s)',ylabel='Critical conflicts (count)');title(ax,'(a) Efficiency–safety frontier');style(ax)
 order=sorted(METHODS,key=lambda m:(T[m]['Overall']['icv_collisions'],T[m]['Overall']['emergency_braking']),reverse=True)
 y=np.arange(10);vals=[T[m]['Overall']['icv_collisions'] for m in order]
 bx.barh(y,vals,color=[C[m] for m in order],height=.6);bx.set_yticks(y,order);bx.set_ylim(9.65,-1.8);bx.set_xlim(0,32);bx.set_xticks([0,10,20]);bx.plot([.76,.76],[0,1],transform=bx.transAxes,c='#CBD5E1',lw=.65)
 bx.text(.88,.945,'Harsh\nbrakes',transform=bx.transAxes,ha='center',va='center',fontsize=11)
 for yy,m,v in zip(y,order,vals):
  bx.text(v+.35,yy,str(v),va='center',size=11,weight='bold' if m=='Ours' else 'normal')
  bx.text(.97,yy,f"{T[m]['Overall']['emergency_braking']:,}",transform=bx.get_yaxis_transform(),ha='right',va='center',size=11,weight='bold' if m=='Ours' else 'normal')
 bx.set_xlabel('ICV-involved collisions (count)');title(bx,'(b) Physical safety (36 scenarios)');style(bx,'x')
 pms=['NonCoop-Rule','VTL-Phase','VP-DFST','PPO','SAC','CGC-Statutory','FCFS-AIM','Ours'];vs=[weighted(records(m,pen=1),'waiting_time') for m in pms]
 cx.barh(np.arange(8),vs,color=[C[m] for m in pms],height=.58)
 cmax=max(35,max(vs)*3.2);focused(cx,'x',2,cmax,.52,0,[0,1,2,25,100]);cx.set_ylim(7.65,-1.8);cx.set_yticks(range(8),pms)
 cx.plot([.80,.80],[0,1],transform=cx.transAxes,c='#CBD5E1',lw=.65);cx.text(.90,.945,'Crit.\nconflicts',transform=cx.transAxes,ha='center',va='center',fontsize=11)
 for yy,m,v in zip(range(8),pms,vs):
  cx.annotate(f'{v:.2f}' if m!='Ours' else f'{v:.3f} s',(v,yy),xytext=((-5 if v>2 else 4),0),textcoords='offset points',ha='right' if v>2 else 'left',va='center',fontsize=11,weight='bold' if m=='Ours' else 'normal',bbox=dict(fc='white',ec='none',pad=.6))
  cx.text(.95,yy,str(total(records(m,pen=1),'critical_conflicts')),transform=cx.get_yaxis_transform(),ha='right',va='center',size=11,weight='bold' if m=='Ours' else 'normal')
 cx.set_xlabel('Mean ICV waiting time (s)');title(cx,'(c) 100% ICV penetration');style(cx,'x')
 PAYLOAD['fig6']={'overall':{m:T[m]['Overall'] for m in METHODS},'p100_wait':dict(zip(pms,vs))};save(fig,6)

def trajectory_data():
 selection=read(E/'figure3_selection.json');case=selection['case'];u,v,a,b,i=selection['opportunity'];begin,end=selection['window']
 from scripts.stage9_metrics import geometry
 for p in ['data/sumo/chongqing_full.net.xml','data/metadata/movement_map.json','data/metadata/junction_82_conflict_matrix.json','data/metadata/junction_82_conflict_zones.json']:track(ROOT/p)
 geom=geometry();result={}
 for m in ['NonCoop-Rule','VTL-Phase','VP-DFST','Ours']:
  rec=next(r for r in records(m) if r['case']==case);path=track(Path(rec['source'])/'vehicle_trajectory.csv')
  with path.open() as f:rows=[r for r in csv.DictReader(f) if r['vehicle_id'] in (u,v) and begin<=float(r['simulation_time'])<=end]
  passages=read(E/'metrics/f1400_p1_s42'/f'{m}.json')['passages'];series=[]
  for vid,lane,other in [(u,a,b),(v,b,a)]:
   point,_,_,half,_=geom.conflicts[(lane,other)][i];conn=geom.connections[lane];ts=[];xs=[];vs=[]
   for r in rows:
    if r['vehicle_id']!=vid:continue
    ln=r['lane_id'];pos=float(r['lane_position'])
    if ln in conn.internal:s=conn.offsets[conn.internal.index(ln)]+pos
    elif r['edge_id']==conn.outgoing_edge:s=conn.path_length+pos
    elif r['distance_to_stop_line']:s=-float(r['distance_to_stop_line'])
    else:continue
    t=float(r['simulation_time']);velocity=float(r['speed'])
    if ts and (t-ts[-1]>.2001 or abs(s-point-xs[-1])>max(velocity,vs[-1])*.2+1):ts.append(float('nan'));xs.append(float('nan'));vs.append(float('nan'))
    ts.append(t);xs.append(s-point);vs.append(velocity)
   passage=next(p for p in passages if p['key']==[vid,lane,other,i]);series.append(dict(vehicle=vid,time=ts,progress=xs,speed=vs,zone=[-half,half+5],passage=passage))
  result[m]=series
 return selection,result

def fig8():
 selection,data=trajectory_data();fig,axs=plt.subplots(2,4,figsize=(13.8,5.8),sharex=True)
 fig.subplots_adjust(left=.07,right=.985,top=.82,bottom=.12,hspace=.18,wspace=.16)
 h=[Line2D([],[],color='#2563EB',lw=2.4,label='Vehicle 1 (lead)'),Line2D([],[],color=C['Ours'],lw=2.4,label='Vehicle 2 (conflicting)'),Patch(fc='#FCE7F3',label='Swept conflict zone'),Line2D([],[],color='#16A34A',ls='--',label='Rolling threshold (3.0 m/s)')]
 legend_style(fig.legend(handles=h,ncol=4,loc='upper center',bbox_to_anchor=(.5,.99),frameon=True))
 for col,(m,series) in enumerate(data.items()):
  for s,color in zip(series,['#2563EB',C['Ours']]):
   axs[0,col].axhspan(*s['zone'],fc='#FCE7F3',ec='#CBD5E1',lw=.6,alpha=.5);axs[0,col].plot(s['time'],s['progress'],c=color,lw=2.4);axs[1,col].plot(s['time'],s['speed'],c=color,lw=2.4)
  gap=max(s['passage']['begin'] for s in series)-min(s['passage']['end'] for s in series);mn=min(float(np.nanmin(s['speed'])) for s in series)
  note(axs[0,col],f'Swept gap: {gap:.1f} s',(.96,.10),ha='right',va='bottom',size=10)
  note(axs[1,col],f'Min speed: {mn:.2f} m/s',(.96,.96),ha='right',size=10,bold=m=='Ours')
  if m=='Ours':
   s=min(series,key=lambda s:np.nanmin(s['speed']));k=int(np.nanargmin(s['speed']));axs[1,col].plot(s['time'][k],s['speed'][k],marker='o',ms=8,mfc='white',mec=C['Ours'],mew=1.7)
  title(axs[0,col],f'({chr(97+col)}) {label(m)}');axs[0,col].set_ylim(-80,42);axs[0,col].set_yticks([-75,-50,-25,0,25])
  axs[1,col].axhspan(3,16,fc='#ECFDF5',zorder=0);axs[1,col].axhline(3,c='#16A34A',ls='--',lw=1)
  axs[1,col].set_ylim(-.4,16);axs[1,col].set_yticks([0,3,8,14]);axs[1,col].set_xlabel('Physical time (s)');axs[1,col].set_xlim(*selection['window']);axs[1,col].xaxis.set_major_locator(MaxNLocator(4))
  for row in range(2):
   style(axs[row,col])
   if col:axs[row,col].tick_params(labelleft=False)
 axs[0,0].set_ylabel('Path progress (m)');axs[1,0].set_ylabel('Longitudinal speed (m/s)');PAYLOAD['fig8']=data;PAYLOAD['fig8_facts']={m:dict(swept_gap_s=max(s['passage']['begin'] for s in series)-min(s['passage']['end'] for s in series),min_window_speed_mps=min(float(np.nanmin(s['speed'])) for s in series),swept_minimum_speed_mps=[s['passage']['minimum_speed_mps'] for s in series]) for m,series in data.items()};save(fig,8)

def fig9():
 fig,axs=plt.subplots(1,3,figsize=(13.8,4.5));fig.subplots_adjust(left=.065,right=.98,top=.87,bottom=.18,wspace=.37);ax,bx,cx=axs;payload={}
 for m in ['PPO','MAPPO','SAC']:
  rs=sorted([read(p) for p in (ROOT/'stage9_evidence/rl_training'/m).glob('episode_*.json')],key=lambda r:r['episode']);assert [r['episode'] for r in rs]==list(range(1,25))
  v=np.array([r['reward'] for r in rs]);windows=[v[max(0,i-3):i+1] for i in range(24)];mean=[np.mean(w) for w in windows];lo=[np.quantile(w,.25) for w in windows];hi=[np.quantile(w,.75) for w in windows]
  ax.fill_between(range(1,25),lo,hi,color=C[m],alpha=.12);curve(ax,m,range(1,25),mean,False);ax.scatter(range(1,25),v,c=C[m],s=8,alpha=.25)
  payload[m]={'episode_rewards':v.tolist(),'rolling_mean':mean,'q25':lo,'q75':hi}
 for x in [8.5,16.5]:ax.axvline(x,c='#94A3B8',lw=.7,ls='--')
 ax.set_xlim(1,24);ax.set_xticks([1,8,16,24]);ax.set(xlabel='Curriculum episode',ylabel='Episode return')
 legend_style(ax.legend(loc='lower left',ncol=3,frameon=True,columnspacing=.7,handlelength=1.3));title(ax,'(a) Reinforcement learning training')
 losses=read(ROOT/'stage8_evidence/all_update_losses.json');v=np.array([r['metrics']['opt/loss'] for r in losses]);assert len(v)==1024
 bx.plot(np.arange(1,1025),v,c='#93C5FD',lw=.65,alpha=.55,label='Raw joint loss');bx.plot(np.arange(32,1025),np.convolve(v,np.ones(32)/32,'valid'),c='#1D4ED8',lw=2.1,label='32-step mean')
 bx.set(xlabel='Domain adaptation update',ylabel='Joint model loss',xlim=(0,1024));bx.set_xticks([0,256,512,768,1024]);note(bx,'Strict validation gating\n(parent checkpoint retained)',(.06,.96),size=10)
 legend_style(bx.legend(loc='center right',frameon=True));title(bx,'(b) World-model domain adaptation')
 evo=read(ROOT/'stage8_evidence/evolution/llm_leaderboard.json');rand=read(ROOT/'stage8_evidence/evolution/random_leaderboard.json');base=read(ROOT/'stage8_evidence/evolution/baselines.json');best=[]
 for g in [1,2,3]:
  vals=[-r['icv_tl_mean_delta_s'] for k,r in evo.items() if k.startswith(f'L8_g{g}_')];rv=[-rand[f'R8_{k}']['icv_tl_mean_delta_s'] for k in [2*g-2,2*g-1]]
  cx.scatter(g+np.linspace(-.035,.035,len(vals)),vals,c='#7E22CE',s=25,marker='o',zorder=6,label='LLM candidates' if g==1 else None)
  cx.scatter([g-.14]*len(rv),rv,c='#0F766E',s=32,marker='D',zorder=5,label='Random candidates' if g==1 else None);best.append(max(vals+[best[-1]] if best else vals))
 cx.plot(np.array([1,2,3])+.14,best,c=C['Ours'],marker='*',ms=10,lw=2.2,label='LLM best-so-far',zorder=10)
 bv=-base['G1_Stage8_CPDAG']['icv_tl_mean_delta_s'];rv=-rand['R8_3']['icv_tl_mean_delta_s'];cx.axhline(bv,c='#1E293B',ls='--',lw=1,label=f'Historical default ({bv:.3f} s)');cx.axhline(rv,c='#0F766E',ls=':',lw=1,label=f'Selected R8_3 ({rv:.3f} s)')
 cx.set(xlabel='Offline generation / random batch',ylabel='ICV time-loss reduction (s)',xlim=(.65,3.4),ylim=(1.525,1.66));cx.set_xticks([1,2,3]);cx.set_yticks([1.53,1.56,1.59,1.62,1.65]);legend_style(cx.legend(loc='upper left',fontsize=10,frameon=True,labelspacing=.35,handlelength=1.5));title(cx,'(c) Operator search (Stage 8 training)')
 for a in axs:style(a)
 payload.update(loss=v.tolist(),llm=evo,random=rand,baseline=base);PAYLOAD['fig9']=payload;save(fig,9)

def fig10():
 fig=plt.figure(figsize=(13.,5.5));gs=fig.add_gridspec(1,3,left=.065,right=.985,top=.74,bottom=.18,width_ratios=[1.05,1,1.2],wspace=.55);ax,bx,cx=[fig.add_subplot(gs[0,i]) for i in range(3)];legend(fig)
 for m in METHODS:
  curve(ax,m,np.array(PENS[:-1])*100,[weighted(records(m,pen=p),'time_loss_delta','HDV') for p in PENS[:-1]])
 ax.axhspan(-.5,0,fc='#ECFDF5');ax.axhline(0,c='black',lw=.8);ax.set_yscale('symlog',linthresh=.5,linscale=1.2);ax.set_ylim(-.5,250);ax.set_yticks([-.5,0,.5,2,10,50,200]);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'));ax.set_xticks([10,20,40,60,80]);ax.set(xlabel='ICV penetration (%)',ylabel='HDV time-loss delta (s)')
 title(ax,'(a) HDV time-loss externality');style(ax)
 order=sorted(METHODS,key=lambda m:T[m]['Overall']['critical_any3'],reverse=True);y=np.arange(len(order))
 for j,(metric,c,lab) in enumerate(zip(['critical_ttc','critical_pet','critical_drac'],['#2563EB','#7C3AED','#EA580C'],['TTC < 1.5 s','PET < 1.0 s',r'DRAC > 3.0 m/s$^2$'])):bx.barh(y+(j-1)*.22,[T[m]['Overall'][metric] for m in order],height=.2,color=c,label=lab)
 bx.set_yticks(y,order);bx.set_ylim(len(order)-.35,-3.6);bx.set_xlim(0,470);bx.set_xticks([0,100,200,300]);bx.axvline(390,c='#CBD5E1',lw=.65);bx.text(434,-1.1,'Union',ha='center',size=10.5)
 for yy,m in zip(y,order):bx.text(454,yy,str(T[m]['Overall']['critical_any3']),va='center',ha='right',size=10.5,weight='bold' if m=='Ours' else 'normal')
 legend_style(bx.legend(loc='upper left',fontsize=10.5,frameon=True,ncol=1,labelspacing=.15,handlelength=1.2,borderpad=.3));bx.set_xlabel('SSM events (count)');title(bx,'(b) Surrogate safety events');style(bx,'x')
 for m in ['PPO','MAPPO','SAC','Ours']:
  vs=np.sort([v for r in records(m) for v in r['groups']['ICV']['time_loss_deltas']]);cx.step(vs,np.arange(1,len(vs)+1)/len(vs),where='post',c=C[m],ls=LS[m],lw=LW[m],zorder=10 if m=='Ours' else 3)
 cx.set_xscale('symlog',linthresh=2);cx.axvline(0,c='black',lw=.8);cx.set(xlim=(-60,85),ylim=(0,1.03),xlabel='Paired ICV time-loss delta (s)',ylabel='Empirical cumulative probability');cx.set_xticks([-50,-10,0,10,50]);cx.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'));cx.set_yticks([0,.25,.5,.75,1]);cx.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'));q=T['Ours']['Overall']['ICV']['time_loss_delta_quantiles']
 note(cx,f"Ours: P50 {q['50']:+.2f} s | P95 {q['95']:+.2f} s\nP99 {q['99']:+.2f} s\nP99: SAC {T['SAC']['Overall']['ICV']['time_loss_delta_quantiles']['99']:.2f} s\nMAPPO {T['MAPPO']['Overall']['ICV']['time_loss_delta_quantiles']['99']:.2f} s | PPO {T['PPO']['Overall']['ICV']['time_loss_delta_quantiles']['99']:.2f} s",(.96,.06),ha='right',va='bottom',size=10)
 title(cx,'(c) Paired single-ICV delta CDF');style(cx)
 PAYLOAD['fig10']={'hdv_delta':{m:[weighted(records(m,pen=p),'time_loss_delta','HDV') for p in PENS[:-1]] for m in METHODS},'ssm':{m:{k:T[m]['Overall'][k] for k in ['critical_ttc','critical_pet','critical_drac','critical_any3']} for m in order},'cdf':{m:sorted(v for r in records(m) for v in r['groups']['ICV']['time_loss_deltas']) for m in ['PPO','MAPPO','SAC','Ours']}};save(fig,10)

def fig11():
 keys=['A0_CGC_Statutory','A1_Dynamic_ICV_ROW','A2_CPDAG_NoNRCE','A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6','A6_Full_Ours','A_NoOccWM'];labels=['A0: Statutory CGC','A1: Dynamic ICV ROW','A2: CP-DAG (no NRCE)','A3: +Two-regime NRCE','A4: +Random op (budget=6)','A5: +Causal-trace LLM op','A6: Full H-CPDAG (Ours)','w/o Conformal occ. WM'];colors=['#64748B','#60A5FA','#3B82F6','#0284C7','#94A3B8','#0F766E','#C81D25','#D97706']
 fig,axs=plt.subplots(1,3,figsize=(13.8,4.8),sharey=True);fig.subplots_adjust(left=.205,right=.98,top=.88,bottom=.16,wspace=.24)
 payload={}
 for col,metric in enumerate(['time_loss','waiting_time','critical_conflicts']):
  ax=axs[col];vals=[T[k]['Overall']['ICV'][metric] if col<2 else T[k]['Overall'][metric] for k in keys];bars=ax.barh(range(8),vals,color=colors,height=.6);bars[4].set_hatch('///');bars[4].set_edgecolor('#64748B');ax.set_yticks(range(8),labels);ax.set_xlim(0,max(vals)*1.40 if max(vals)>0 else 1);ax.set_ylim(7.7,-.7)
  for yy,v in enumerate(vals):ax.text(v+(.015 if col<2 else 1.3),yy,f'{v:.3f}' if col<2 else f"{v} | {T[keys[yy]]['Overall']['icv_collisions']} col.",va='center',size=10.5,weight='bold' if yy==6 else 'normal')
  ax.set_xlabel(['Mean ICV time loss (s)','Mean ICV waiting time (s)','Critical conflicts (count)'][col]);title(ax,['(a) Travel efficiency','(b) Waiting burden','(c) Conflict and collision safety'][col]);style(ax,'x');payload[metric]=vals
 PAYLOAD['fig11']=payload;save(fig,11)

def fig12():
 latency=read(E/'latency.json')['results'];ms=['VTL-Phase','FCFS-AIM','VP-DFST','PPO','MAPPO','SAC','A5_CPDAG_NRCE_LLM6','Ours'];cols=[C.get(m,'#0F766E') for m in ms]
 fig,(ax,bx)=plt.subplots(1,2,figsize=(13.2,4.6));fig.subplots_adjust(left=.065,right=.98,top=.88,bottom=.16,wspace=.26)
 vals=[np.array(sum([latency[m][str(f)]['samples_ms'] for f in FLOWS],[])) for m in ms]
 bp=ax.boxplot(vals,patch_artist=True,showfliers=False,widths=.52,medianprops=dict(color='black',lw=1.5),whiskerprops=dict(color='black',lw=1),capprops=dict(color='black',lw=1))
 for p,c in zip(bp['boxes'],cols):p.set(fc=c,ec='black',lw=.8,alpha=.75)
 ax.set_yscale('log');ax.set_ylim(.04,max(2200,max(float(np.percentile(v,95)) for v in vals)*4));ax.set_xticks(range(1,9),['VTL','FCFS','VP','PPO','MAPPO','SAC','A5','A6\nOurs']);ax.set_ylabel('Warm-run decision latency (ms)');ax.set_yticks([.1,1,10,100,1000]);ax.yaxis.set_minor_locator(NullLocator())
 fig._median_labels=[];fig._box_artists=bp['boxes']+bp['whiskers']+bp['caps']+bp['medians'];stats={}
 for i,(m,v) in enumerate(zip(ms,vals),1):
  med=float(np.median(v));high=float(max(bp['whiskers'][2*(i-1)+1].get_ydata()));x,y=(i,high*1.38)
  t=ax.text(x,y,f'{med:.2f}',ha='center',va='bottom',fontsize=10.5,weight='bold',bbox=dict(fc='white',ec='none',pad=.6));fig._median_labels.append(t);stats[m]={'median':med,'whisker_high':high,'label_xy':[x,y]}
 ax.text(4.5,265,'200 ms control-cycle budget',ha='center',va='bottom',fontsize=10.5)
 title(ax,'(a) Per-step warm-run latency distribution')
 for m in ms:
  yy=[latency[m][str(f)]['p99_ms'] for f in FLOWS]
  if m in C:curve(bx,m,FLOWS,yy)
  else:bx.plot(FLOWS,yy,c='#0F766E',ls='--',marker='D',lw=1.8,label='A5 (LLM op)')
  if m in ['VTL-Phase','Ours']:
   for f,v in zip(FLOWS,yy):
    off=(10,-20) if m=='VTL-Phase' and f==800 else (0,10)
    bx.annotate(f'{v:.1f}',(f,v),xytext=off,textcoords='offset points',ha='center',size=10.5,weight='bold' if m=='Ours' else 'normal',bbox=dict(fc='white',ec='none',alpha=.9,pad=.3))
 bx.set_yscale('log');bx.set_ylim(max(.01,min(latency[m][str(f)]['p99_ms'] for m in ms for f in FLOWS)*.5),max(1800,max(latency[m][str(f)]['p99_ms'] for m in ms for f in FLOWS)*2));bx.set_xlim(740,1490);bx.set_xticks(FLOWS);bx.set(xlabel='Traffic demand (veh/h)',ylabel='P99 decision latency (ms)');bx.yaxis.set_minor_locator(NullLocator());bx.set_position([.585,.16,.265,.72]);legend_style(bx.legend(loc='center left',bbox_to_anchor=(1.02,.50),frameon=True,ncol=1,columnspacing=.8,handlelength=1.5,fontsize=10.5))
 title(bx,'(b) P99 tail latency under demand scaling')
 for a in [ax,bx]:a.axhspan(200,a.get_ylim()[1],fc='#FEE2E2',zorder=0);a.axhline(200,c=C['Ours'],ls='--',lw=1.2);style(a)
 note(bx,'> 200 ms budget violation',(.04,.97),size=10);PAYLOAD['fig12']={'pooled':stats,'p99':{m:{str(f):latency[m][str(f)]['p99_ms'] for f in FLOWS} for m in ms}};save(fig,12)

def network():
 root=ET.parse(track(ROOT/'data/sumo/chongqing_full.net.xml')).getroot();j=next(j for j in root.iter('junction') if j.get('id')=='82')
 xy=lambda s:np.array([list(map(float,t.split(','))) for t in s.split()]);center=np.array([float(j.get('x')),float(j.get('y'))]);lanes=[]
 for e in root.iter('edge'):
  for l in e.findall('lane'):
   q=xy(l.get('shape'))
   if np.any(np.linalg.norm(q-center,axis=1)<160):lanes.append(dict(id=l.get('id'),edge=e.get('id'),points=q,width=float(l.get('width',3.2))))
 return center,xy(j.get('shape')),lanes,j.get('incLanes').split()
NETWORK=None
def net():
 global NETWORK
 if NETWORK is None:NETWORK=network()
 return NETWORK

def body(v):
 theta=np.deg2rad(v['angle']);d=np.array([np.sin(theta),np.cos(theta)]);return np.array([v['x'],v['y']])-d*v['length']/2

SPEEDMAP=LinearSegmentedColormap.from_list('icv_speed',['#38BDF8','#06B6D4','#10B981'])
def road(ax,mini=False):
 """SUMO pavement and connectors; decorative furniture is illustrative."""
 from shapely.geometry import LineString,Polygon as SP,MultiPoint,box as SB
 from shapely.ops import unary_union
 center,poly,lanes,incoming=net();external=[l for l in lanes if not l['id'].startswith(':')]
 pavement=unary_union([LineString(l['points']-center).buffer(l['width']/2,cap_style=2,join_style=2) for l in external]+[SP(poly-center)])
 def paint(g,fc,ec='none',lw=.5,z=1):
  for p in [g] if g.geom_type=='Polygon' else g.geoms:
   if p.geom_type=='Polygon':ax.add_patch(Polygon(np.asarray(p.exterior.coords),fc=fc,ec=ec,lw=lw,zorder=z))
 ax.set_facecolor('#F8FAFC');garden=SB(-60,-50,60,50).intersection(pavement.buffer(11)).difference(pavement.buffer(5.2)).buffer(-.6).buffer(.6)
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
 p=body(v)-center;stop=v['speed']<.5;c='#DC2626' if stop else ('#F59E0B' if not v['is_icv'] else SPEEDMAP(min(v['speed']/13.89,1)))
 if stop:ax.add_patch(Circle(p,2.8,fc='#DC2626',ec='none',alpha=.19,zorder=6))
 tr=Affine2D().rotate_deg(-v['angle']).translate(*p)+ax.transData;w=1.95;l=v['length']
 ax.add_patch(FancyBboxPatch((-w/2,-l/2),w,l,boxstyle='round,pad=0,rounding_size=.28',transform=tr,fc=c,ec='#0F172A',lw=.65,zorder=8))
 for yy in [.15,-.30]:ax.add_patch(Rectangle((-w*.36,l*yy),w*.72,l*.15,fc='#1F3A60',ec='#BFDBFE',lw=.25,transform=tr,zorder=9))
 if stop and not v['is_icv']:ax.add_patch(Rectangle((-w*.25,-l*.04),w*.5,l*.12,fc='#F59E0B',ec='none',transform=tr,zorder=10))

def showcase():
 facts=read(OUT/'fig7_showcase_facts.json');full={}
 for m in ['NonCoop-Rule','VTL-Phase','Ours']:
  a=read(TRACE/(m+'_audit.json'));p=track(TRACE/(m+'.jsonl'));assert sha(p)==a['replay_sha256'] and a['all_logged_frames_match_official'];full[m]=[json.loads(l) for l in p.read_text().splitlines()]
 return facts,full

def fig7():
 facts,full=showcase();W,H=12.6,11.8;fig=plt.figure(figsize=(W,H));center=np.asarray(facts['geometry']['center_xy_m']);times=facts['snapshot_times_seconds'];ms=['NonCoop-Rule','VTL-Phase','Ours']
 h=[Line2D([],[],marker='s',ls='',c='#06B6D4',label=r'ICV (moving $\geq$ 0.5 m/s)'),Line2D([],[],marker='s',ls='',c='#F59E0B',label='HDV (statutory autonomy)'),Line2D([],[],marker='s',ls='',c='#DC2626',label='Stopped / queuing (< 0.5 m/s)'),Line2D([],[],c='#10B981',lw=2.5,label='1.8 s motion trail')]
 legend_style(fig.legend(handles=h,ncol=4,loc='upper center',bbox_to_anchor=(.52,.998),frameon=True,columnspacing=.8,handlelength=1.2,fontsize=12))
 xs=[.85,3.78,6.71,9.64];w=2.78;h=w*72/88;ys=[8.82,6.16,3.50]
 for i,t in enumerate(times):fig.text((xs[i]+w/2)/W,11.29/H,f'$t_{i+1}$ = {t:.1f} s',ha='center',size=13.5,weight='bold')
 for row,m in enumerate(ms):
  fig.text(.31/W,(ys[row]+h/2)/H,f'({chr(97+row)}) {label(m)}',rotation=90,ha='center',va='center',size=13.5,weight='bold')
  for col,t in enumerate(times):
   ax=fig.add_axes([xs[col]/W,ys[row]/H,w/W,h/H]);road(ax);fr=next(f for f in full[m] if abs(f['time']-t)<.001);metric=next(f for f in facts['telemetry'][m] if abs(f['time']-t)<.001)
   for v in fr['vehicles']:
    if not np.all(np.abs(body(v)-center)<=[44,36]):continue
    if v['speed']>=.5:
     hist=[body(vv)-center for prev in full[m] if t-1.80001<=prev['time']<=t+.00001 for vv in prev['vehicles'] if vv['veh_id']==v['veh_id']]
     q=np.asarray(hist);c='#F59E0B' if not v['is_icv'] else SPEEDMAP(min(v['speed']/13.89,1))
     for k in range(len(q)-1):f=(k+1)/(len(q)-1);ax.plot(q[k:k+2,0],q[k:k+2,1],c=c,lw=.4+2*f,alpha=.1+.5*f,zorder=6,solid_capstyle='round')
    vehicle(ax,v,center)
   speed=metric['approach_junction_mean_speed_mps'];s=f'{speed:.1f}' if speed is not None else 'n/a'
   fig.text((xs[col]+w/2)/W,(ys[row]-.18)/H,f"Queue: {metric['queue_count']} veh | Speed: {s} m/s",ha='center',va='center',size=11.5,bbox=dict(boxstyle='round,pad=.3',fc='white',ec='#CBD5E1',lw=.75))
   if row==0 and col==0:
    ax.add_patch(Rectangle((-41,23),23,11,fc='white',ec='#CBD5E1',lw=.5,zorder=15));ax.plot([-39,-29],[26,26],c='black',lw=1.5,zorder=16);ax.text(-34,30,'10 m',ha='center',size=10,zorder=16);ax.text(-23,29,r'N$\uparrow$',ha='center',size=10,zorder=16)
   if row==0 and col==2:
    ev=next(e for e in facts['methods'][m]['official_ssm_critical_records'] if e['metric']=='minTTC');pair=[body(v)-center for v in fr['vehicles'] if v['veh_id'] in [ev['ego'],ev['foe']]]
    if pair:
     pos=np.array([float(x) for x in ev['position'].split(',')])-center;rad=7;ax.add_patch(Circle(pos,rad,fc='none',ec='#DC2626',lw=1.5,ls='--',zorder=12))
    note(ax,f"SSM TTC: {float(ev['value']):.2f} s\n(event at {float(ev['time']):.1f} s)",(.97,.97),ha='right',size=10)
   if row==2 and col==2:note(ax,'Staggered pass-by',(.97,.97),ha='right',size=10)
 legend(fig,ms,y=3.20/H,ncol=3)
 axes=[]
 for r_idx,(yy,lab) in enumerate([(2.04,'Queue (veh)'),(1.25,'Speed (m/s)'),(.46,'Min TTC (s)')]):
  a=fig.add_axes([1.45/W,yy/H,(xs[-1]+w-1.45)/W,.56/H]);a.set_xlim(facts['window_seconds'][0]-.1,facts['window_seconds'][1]+.1);a.set_ylabel(lab.replace(' (','\n('),rotation=0,ha='right',va='center',labelpad=14);style(a);axes.append(a)
  for i,t in enumerate(times):
   a.axvline(t,c='#94A3B8',ls='--',lw=.65)
   if r_idx==0:a.text(t,1.05,f'$t_{i+1}$',transform=a.get_xaxis_transform(),ha='center',va='bottom',size=10.5)
 for m in ms:
  fs=facts['telemetry'][m];ts=[f['time'] for f in fs];kw=dict(c=C[m],lw=2.4 if m=='Ours' else 1.8,ls=LS[m],zorder=10 if m=='Ours' else 3)
  axes[0].step(ts,[f['queue_count'] for f in fs],where='post',**kw);axes[1].plot(ts,[f['approach_junction_mean_speed_mps'] for f in fs],**kw);axes[2].plot(ts,[10 if f['min_projected_body_ttc_s'] is None else f['min_projected_body_ttc_s'] for f in fs],**kw)
 axes[0].set_ylim(-1,max(f['queue_count'] for series in facts['telemetry'].values() for f in series)+2);axes[0].yaxis.set_major_locator(MaxNLocator(3,integer=True));axes[1].set_ylim(-.5,15.5);axes[1].set_yticks([0,7,14]);axes[2].set_ylim(-.4,10.7);axes[2].set_yticks([0,5,10],['0','5',r'$\geq$10']);axes[2].axhspan(0,1.5,fc='#FEE2E2',zorder=0);axes[2].axhline(1.5,c='#B91C1C',ls='--',lw=1)
 note(axes[2],'Critical threshold (1.5 s)',(.03,.35),size=10);axes[2].set_xlabel('Physical time (s)')
 for a in axes[:2]:a.tick_params(labelbottom=False)
 PAYLOAD['fig7']={'telemetry':facts['telemetry'],'scenario':facts['scenario'],'snapshots':times};save(fig,7)

# The following compact schematics are conceptual, not sampled measurements.
def fan(ax,x,y,w,h):
 q=np.linspace(0,1,40);mid=.20+.48*q
 ax.fill_between(x+q*w,y+(mid-.08-.14*q)*h,y+(mid+.08+.14*q)*h,fc='#BFDBFE',zorder=3)
 ax.fill_between(x+q*w,y+(mid-.04-.07*q)*h,y+(mid+.04+.07*q)*h,fc='#3B82F6',alpha=.7,zorder=4)
 ax.plot(x+q*w,y+mid*h,c=NAVY,lw=1.2,zorder=5)
 ax.plot([x,x,x+w],[y+h,y,y],c=NAVY,lw=.7,zorder=5)
def dag(ax,x,y,w,h,six=False):
 points=[(0,.75),(.32,1),(.35,.2),(1,.55)] if not six else [(0,.65),(.3,1),(.66,.92),(1,.45),(.65,0),(.2,.1)]
 es=[(0,1),(0,2),(1,3),(2,3)] if not six else [(0,1),(0,5),(1,2),(1,4),(2,3),(3,4),(4,5)]
 p=[(x+a*w,y+b*h) for a,b in points]
 for i,j in es:
  a=np.asarray(p[i]);b=np.asarray(p[j]);d=(b-a)/np.linalg.norm(b-a);arrow(ax,a+d*.13,b-d*.13,scale=10)
 for i,(xx,yy) in enumerate(p):ax.add_patch(Circle((xx,yy),.13,fc=[BLUE,PEACH,SAGE,GOLD,LAV,BLUE][i],ec=NAVY,lw=.9,zorder=5));text(ax,xx,yy,['N','S','E','W','N','S'][i],10,zorder=6)
 if not six:ax.plot([p[0][0],p[3][0]],[p[0][1]-.2,p[3][1]-.2],c='#0F766E',lw=1,ls='--',zorder=4)
def shield(ax,x,y,s=.65):
 ax.add_patch(Polygon([(x-s/2,y+s*.5),(x+s/2,y+s*.5),(x+s*.4,y-s*.1),(x,y-s*.5),(x-s*.4,y-s*.1)],fc=SAGE,ec=NAVY,lw=1.1,zorder=3));ax.plot([x-.16*s,x-.02*s,x+.24*s],[y,y-.15*s,y+.22*s],c=NAVY,lw=1.2,zorder=4)
def branches(ax,x,y,w,h):
 for i in range(3):
  yy=y+(i+.5)*h/3;ax.plot([x,x+w*.22,x+w*.70,x+w],[y+h/2,yy,yy, y+h/2],c=['#2563EB','#0F766E','#D97706'][i],lw=1.3,zorder=3)
 text(ax,x+w*.46,y+h+.13,r'$\xi_{1:K}$',11)
def module(ax,x,y,w,h,n,head,fill):
 box(ax,x,y,w,h,fill);ax.add_patch(Circle((x+.29,y+h-.32),.17,fc=NAVY,ec=NAVY,zorder=5));t=text(ax,x+.29,y+h-.32,str(n),11,True,color='white',zorder=6);t._module_badge=True;text(ax,x+.58,y+h-.32,head,11.5,True,ha='left')
def fig1():
 W,H=13.6,13.8;fig,ax=canvas(W,H)
 frame(ax,.22,10.25,13.16,3.30,'(a) Mixed-Traffic Conflict Coupling and Differentiated Right-of-Way Reconstruction')
 box(ax,.43,10.48,3.40,2.56,BLUE);text(ax,2.13,12.79,'Chongqing Junction 82',12,True)
 mini=fig.add_axes([.60/W,11.02/H,1.95/W,1.60/H]);center=road(mini,True);facts,full=showcase();f=next(f for f in full['Ours'] if f['time']==facts['snapshot_times_seconds'][2])
 for v in f['vehicles']:vehicle(mini,v,center)
 for r in [7,12,17]:mini.add_patch(Arc((18,15),r,r,theta1=0,theta2=105,ec='#60A5FA',lw=.9,alpha=.6,zorder=12))
 text(ax,3.10,11.83,'4 approaches\n12 movements',10.5);text(ax,2.12,10.72,'Mixed HDV + ICV traffic',11)
 text(ax,6.40,12.81,'Rule Reconstruction by Conflict Pair',12,True)
 box(ax,4.25,10.48,4.56,2.05,'white');card(ax,4.88,11.56,3.72,.75,'ICV–HDV Conflict','Zero-Intrusion Statutory Priority\n(0 HDV commands)',PEACH,11,10.5)
 shield(ax,4.57,11.94,.40);card(ax,4.88,10.67,3.72,.70,'ICV–ICV Conflict','Minimum-Interference Dynamic ROW',SAGE,11,10.5)
 arrow(ax,(3.91,11.67),(4.22,11.67));ax.plot([4.46,4.46],[11.03,11.60],c=NAVY,lw=1);arrow(ax,(4.46,11.03),(4.82,11.03),scale=9)
 box(ax,9.13,10.48,4.02,2.56,LAV);text(ax,11.14,12.79,'Seamless Multi-Regime Transition',11.5,True)
 for yy,s in [(12.10,'Low-Flow Mixed (Free Passage)'),(11.48,'Medium/High Mixed (Guided Weaving)'),(10.86,'100% ICV (Signal-Free Pass-By)')]:card(ax,9.36,yy-.22,3.56,.44,s,fill='white',hs=10.5)
 for yy in [11.83,11.21]:arrow(ax,(11.14,yy),(11.14,yy-.12),scale=10)
 arrow(ax,(8.84,11.67),(9.08,11.67));arrow(ax,(6.8,10.18),(6.8,9.91),scale=22)
 frame(ax,.22,3.50,13.16,6.35,'(b) Hierarchical H-CPDAG Core Architecture',dash=False)
 frame(ax,.43,3.73,5.55,5.52,'(1) Predictive modeling and offline synthesis',fill='#F8FAFC')
 frame(ax,6.19,3.73,6.96,5.52,'(2) Conflict scheduling and guarded execution',fill='#F8FAFC')
 module(ax,.66,6.69,5.09,1.95,1,'Dual Conformal World Models',BLUE);fan(ax,.88,7.07,1.1,.86)
 text(ax,3.89,7.70,r'$[\hat l_h-q_\alpha,\;\hat u_h+q_\alpha]$',12);text(ax,3.89,7.19,r'Boundary-latched $d_i$ at $s_{\mathrm{bound}}$',11)
 arrow(ax,(3.20,6.63),(3.20,6.30),scale=16)
 module(ax,.66,3.98,5.09,2.27,2,'Causal-Trace LLM Synthesizer (CT-Eureka)',PEACH)
 for xx,ww,head in [( .84,1.30,'Divergence\nTensor\nFork / Queue\n/ Cliff'),(2.46,1.40,'LLM Symbolic\nMutation +\nAST Verifier'),(4.18,1.37,'Frozen Operator\n'+r'$f_{\mathrm{LLM}}(z_{ij})$'+'\n0 ms online cost')]:card(ax,xx,4.43,ww,1.14,head,fill='white',hs=10.5)
 arrow(ax,(2.17,5.0),(2.43,5.0));arrow(ax,(3.89,5.0),(4.15,5.0))
 module(ax,6.43,7.11,6.48,1.53,3,'Multi-Scale Core-Subgraph CP-DAG',GOLD);dag(ax,6.78,7.49,1.03,.48)
 text(ax,10.38,7.79,r'$r^*=\mathrm{clip}_{[a,b]}\!\left(\frac{w_yD}{w_r+w_y}\right),\quad y^*=D-r^*$',12);text(ax,10.38,7.34,r'Conflict arcs and zero-shift $E_{\mathrm{keep}}$ lock',10.5)
 arrow(ax,(9.67,7.05),(9.67,6.84))
 module(ax,6.43,5.59,6.48,1.20,4,'Two-Regime Non-Regression Execution (NRCE)',LAV)
 card(ax,6.65,5.78,2.57,.42,r'Upstream > 26 m: overdue boost $\tilde w_i$',fill=BLUE,hs=10)
 text(ax,9.55,5.98,'26 m\ngate',10);card(ax,9.96,5.75,2.71,.48,'Proximal ≤ 26 m: hold release\n+ swept guard',fill=SAGE,hs=10)
 arrow(ax,(9.67,5.53),(9.67,5.32))
 module(ax,6.43,3.98,6.48,1.29,5,'Online Vectorized Exact-CRN Latent Tie-Breaker',BLUE);branches(ax,6.72,4.18,1.50,.37)
 text(ax,9.46,4.43,r'$\widehat{\Delta V}(a,a_0)$',12);shield(ax,10.60,4.40,.46);text(ax,11.77,4.42,r'$\mathcal{O}_i\cap\mathcal{O}_j=\varnothing$',12)
 arrow(ax,(6.8,3.43),(6.8,3.16),scale=22)
 frame(ax,.22,.23,13.16,2.87,'(c) Closed-Loop Spatiotemporal Interweaving and Benchmark Outcomes')
 box(ax,.43,.46,4.12,2.07,'#F8FAFC');text(ax,2.49,2.27,'Statutory / Virtual-Red Queueing',11,True)
 ax.add_patch(Rectangle((.72,1.65),3.50,.35,fc='#E5E7EB',ec='none'));ax.plot([2.7,2.7],[1.62,2.03],c='black',lw=2)
 for x in [1.,1.51,2.02]:ax.add_patch(Rectangle((x,1.76),.35,.15,fc='#DC2626',ec=NAVY,lw=.5))
 text(ax,2.49,1.36,'H-CPDAG Staggered Pass-By',11,True)
 for k in range(4):
  ax.add_patch(Rectangle((.86+k*.78,.77),.34,.15,fc='#2563EB',ec=NAVY,lw=.5));ax.add_patch(Rectangle((1.33+k*.78,.57),.14,.32,fc='#0F766E',ec=NAVY,lw=.5))
 text(ax,4.10,.78,r'$h_c$',11)
 o=T['Ours']['Overall'];b=T['NonCoop-Rule']['Overall'];wait=100*(1-o['ICV']['waiting_time']/b['ICV']['waiting_time']);tl=100*(1-o['ICV']['time_loss']/b['ICV']['time_loss']);crit=100*(1-o['critical_conflicts']/b['critical_conflicts'])
 card(ax,4.81,.46,4.04,2.07,'Efficiency Gains vs. NonCoop-Rule',f"−{wait:.1f}% mean ICV wait\n{b['ICV']['waiting_time']:.2f} to {o['ICV']['waiting_time']:.2f} s\n−{tl:.1f}% ICV time loss ({b['ICV']['time_loss']:.2f} to {o['ICV']['time_loss']:.2f} s)\n{weighted(records('Ours',pen=1),'waiting_time'):.3f} s mean wait at 100% ICV",SAGE,11,11)
 card(ax,9.10,.46,4.05,2.07,'Safety & Zero-Intrusion HDV Externality',f"{b['icv_collisions']} to {o['icv_collisions']} ICV-involved collisions (−{100*(1-o['icv_collisions']/b['icv_collisions']):.1f}%)\n−{crit:.1f}% critical conflicts ({b['critical_conflicts']} to {o['critical_conflicts']})\n{weighted(records('Ours'),'time_loss_delta','HDV'):+.3f} s mean HDV time-loss delta",PEACH,10.5,10.5)
 PAYLOAD['fig1']={'wait_reduction_pct':wait,'time_loss_reduction_pct':tl,'critical_reduction_pct':crit};save(fig,1)

def fig2():
 fig,ax=canvas(13.4,5.8)
 frame(ax,.20,.22,3.02,5.36,'Multi-Approach State &\nSwept-Conflict Encoding')
 for i in range(3):box(ax,.52+i*.10,4.10+i*.09,2.10,.40,BLUE)
 text(ax,1.77,4.48,r'$[s_i,\;v_i,\;a_i,\;\ell_i]$',12)
 arrow(ax,(1.72,4.02),(1.72,3.80))
 for y,lab,fill in [(3.35,'Linear',BLUE),(2.73,'Multi-Head Attention',GOLD),(2.11,'LayerNorm',SAGE)]:
  card(ax,.61,y,2.20,.43,lab,fill=fill,hs=11)
  if y>2.11:arrow(ax,(1.71,y-.04),(1.71,y-.16),scale=10)
 ax.add_patch(Rectangle((.65,.90),2.1,.42,fc=BLUE,ec=NAVY,lw=.7));ax.add_patch(Polygon([(1.26,.56),(1.68,.56),(2.12,1.63),(1.70,1.63)],fc=SAGE,ec=NAVY,lw=.7));ax.add_patch(Polygon([(1.40,.90),(1.83,.90),(2.00,1.32),(1.57,1.32)],fc=PEACH,ec=NAVY,lw=.8));text(ax,1.71,.45,r'Swept polygon $[s_{ic}^{-},s_{ic}^{+}]$',10.5)
 ax.plot([3.30,3.49,3.49],[2.90,2.90,4.33],c=NAVY,lw=1.2);ax.plot([3.49,3.49],[2.9,1.67],c=NAVY,lw=1.2);arrow(ax,(3.49,4.33),(3.72,4.33));arrow(ax,(3.49,1.67),(3.72,1.67))
 frame(ax,3.77,3.04,9.42,2.54,'Branch A: Conformal HDV Swept-Occupancy Predictor')
 card(ax,3.98,4.11,1.68,.81,'Quantile\nAttention Head',fill=BLUE,hs=11);arrow(ax,(5.69,4.51),(5.94,4.51))
 card(ax,5.99,4.11,1.49,.81,'Raw Interval',r'$[\hat l_h,\hat u_h]$',PEACH,11,12);arrow(ax,(7.51,4.51),(7.76,4.51));text(ax,7.96,4.51,r'$\oplus$',24);text(ax,7.96,3.95,r'Calibration $q_\alpha$',10.5)
 arrow(ax,(8.18,4.51),(8.43,4.51));card(ax,8.48,4.08,4.48,.87,'Calibrated Tube',r'$\widehat{\mathcal{T}}_h=[\hat l_h-q_\alpha,\hat u_h+q_\alpha]$',BLUE,11,12)
 fan(ax,4.15,3.29,2.40,.60);text(ax,6.91,3.49,r'Horizon',10.5);text(ax,10.42,3.50,r'Conformal coverage $\geq 1-\alpha$',11)
 frame(ax,3.77,.22,9.42,2.53,'Branch B: Boundary-Anchored Counterfactual Reference Predictor')
 ax.add_patch(Rectangle((4.03,1.44),2.06,.39,fc='#CBD5E1',ec=NAVY,lw=.7));ax.plot([5.10,5.10],[1.25,2.02],c=NAVY,lw=1.1,ls='--');ax.add_patch(Rectangle((4.55,1.54),.42,.17,fc=C['Ours'],ec=NAVY,lw=.6));text(ax,5.05,1.04,r'$s_i=s_{\mathrm{bound}}$',11);text(ax,5.05,.61,'Entry Latch',11,True);ax.add_patch(Arc((4.28,1.05),.22,.24,theta1=0,theta2=180,ec=NAVY,lw=1.2));ax.add_patch(Rectangle((4.15,.88),.26,.20,fc=GOLD,ec=NAVY,lw=1.0))
 arrow(ax,(6.13,1.65),(6.39,1.65));card(ax,6.44,1.20,2.10,.90,'Causal Context\nEncoder','Observed state only',SAGE,11,10.5)
 arrow(ax,(8.58,1.65),(8.84,1.65));card(ax,8.89,1.20,1.83,.90,'Frozen\nCounterfactual',r'Deadline $d_i$',BLUE,11,11)
 arrow(ax,(10.76,1.65),(11.02,1.65));card(ax,11.07,1.20,1.88,.90,'Non-Regression\nGate',r'$t_i\leq d_i+\epsilon_i$',GOLD,11,11)
 text(ax,9.69,.64,'Boundary-frozen reference; observed state only',10.5);save(fig,2)

def fig3():
 W,H=13.6,5.9;fig,ax=canvas(W,H)
 frame(ax,.20,.22,3.28,5.46,'Connected Core-Subgraph\nExtraction',fill='#F2F8EE')
 dag(ax,.76,3.58,2.09,1.03,True);arrow(ax,(1.84,3.39),(1.84,3.03),scale=18);dag(ax,.82,1.97,1.95,.75)
 text(ax,1.84,1.52,r'$\pi\;\Rightarrow\;\leq 4C$ acyclic branches',11)
 card(ax,.45,.55,2.78,.59,'Zero-Shift Pre-Commitment '+r'$E_{\mathrm{keep}}$',fill=SAGE,hs=10.5)
 arrow(ax,(3.53,2.9),(3.77,2.9))
 frame(ax,3.82,.22,5.26,5.46,'Bilateral Minimum-Interference\nTiming Allocator',fill='#FFF5D6',dash=False)
 card(ax,4.08,4.11,4.73,.60,r'$\min_{r+y=D}\;w_r r^2+w_y y^2$',fill='white',hs=14)
 card(ax,4.08,3.27,4.73,.62,r'$r^*=\mathrm{clip}_{[a,b]}\!\left(\frac{w_yD}{w_r+w_y}\right),\quad y^*=D-r^*$',fill='white',hs=13)
 # Conceptual space-time schematic uses no experimental coordinates.
 mini=fig.add_axes([4.57/W,.89/H,3.95/W,1.86/H]);mini.set(xlim=(0,10),ylim=(0,10));mini.axhspan(4,6,fc='#FCE7F3');mini.plot([0,10],[0,10],c='#94A3B8',ls='--',lw=1.1);mini.plot([0,10],[10,0],c='#94A3B8',ls='--',lw=1.1);mini.plot([0,7],[1,10],c='#0F766E',lw=2);mini.plot([4,10],[0,8],c='#2563EB',lw=2);mini.set_xticks([]);mini.set_yticks([]);mini.set_xlabel('Time',fontsize=10.5);mini.set_ylabel('Conflict-zone progress',fontsize=10.5);style(mini)
 note(mini,r'Lead: $-r^*$',(.03,.95),size=10);note(mini,r'Follower: $+y^*$',(.97,.05),ha='right',va='bottom',size=10);mini.annotate('',xy=(6.9,5),xytext=(3.1,5),arrowprops=dict(arrowstyle='<->',lw=.8));mini.text(5.0,5.75,r'$h_c$',ha='center',size=11)
 arrow(ax,(9.13,2.9),(9.37,2.9))
 frame(ax,9.42,.22,3.98,5.46,'Two-Regime Non-Regression\nEnvelope (NRCE)',fill='#F5F2FA')
 ax.add_patch(Rectangle((9.74,4.40),3.30,.25,fc='#CBD5E1',ec=NAVY,lw=.7));ax.plot([12.72,12.72],[4.32,4.74],c='black',lw=2);ax.add_patch(Rectangle((10.30,4.44),.42,.16,fc=C['Ours'],ec=NAVY,lw=.5));arrow(ax,(10.84,4.52),(11.84,4.52),scale=12)
 card(ax,9.68,3.03,3.46,1.00,'Regime 1: Upstream (> 26 m)','Overdue NCF priority promotion\n'+r'$\tilde w_i=w_i(1+\gamma_{\mathrm{ncf}}\delta_i^{\mathrm{lat}})$',BLUE,11,11)
 ax.plot([9.72,13.11],[2.72,2.72],c=NAVY,ls='--',lw=.9);text(ax,11.42,2.48,'26 m Proximal Threshold',10.5)
 card(ax,9.68,1.13,3.46,1.10,'Regime 2: Proximal (≤ 26 m)','Uncertified hold release\nStaging-pocket decoupling\napproach_holds swept guard',SAGE,11,10.5)
 arrow(ax,(11.41,1.08),(11.41,.86));text(ax,11.41,.59,r'Feasible Target Speeds $u_t^{\mathrm{ICV}}$',11,True);save(fig,3)

def fig4():
 fig,ax=canvas(13.6,5.8)
 text(ax,6.8,5.58,'Offline Synthesis  |  Online Execution (0 ms LLM latency)',12,True)
 ax.plot([6.80,6.80],[.22,5.33],c='#94A3B8',ls='--',lw=.9)
 frame(ax,.20,.22,6.33,5.06,'Offline CT-Eureka Causal-Trace Symbolic Discovery')
 card(ax,.43,3.24,2.60,1.30,'(1) Paired Rollouts','Controlled vs. NonCoop-Rule',BLUE,11,10.5)
 ax.plot([.70,1.45,2.55],[3.48,3.58,3.68],c='#2563EB',lw=1.2,zorder=3);ax.plot([.70,1.45,2.55],[3.48,3.48,3.32],c=C['Ours'],lw=1.2,zorder=3)
 arrow(ax,(3.07,3.88),(3.42,3.88));card(ax,3.47,3.24,2.82,1.30,'(2) Causal Divergence Tensor','Fork / Queue / Gap-Cliff',PEACH,11,10.5)
 for xx,h in [(3.9,.22),(4.4,.37),(4.9,.18),(5.4,.31)]:ax.add_patch(Rectangle((xx,3.34),.25,h*.48,fc=NAVY,ec='none',zorder=3))
 arrow(ax,(4.88,3.18),(4.88,2.92));card(ax,3.47,1.91,2.82,.95,'(3) LLM Symbolic Generator','Bounded operator mutation',LAV,11,10.5)
 arrow(ax,(3.42,2.51),(3.07,2.51));card(ax,.43,1.91,2.60,.95,'(4) AST Whitelist &\nBounded-Domain Verifier',fill=SAGE,hs=11)
 arrow(ax,(3.07,2.15),(3.42,2.15),scale=11)
 ax.plot([.34,.34,1.74],[2.4,4.74,4.74],c=NAVY,lw=.9);arrow(ax,(1.74,4.74),(1.74,4.58),scale=11)
 arrow(ax,(1.73,1.85),(1.73,1.49));card(ax,.43,.54,5.86,.88,'Frozen Symbolic Operator',r'$f_{\mathrm{LLM}}(z_{ij})\;\rightarrow\;(w_r,w_y,\delta_{\mathrm{rec}})$',GOLD,12,13)
 frame(ax,7.07,.22,6.33,5.06,'Online Vectorized Exact-CRN Latent Tie-Breaker')
 card(ax,7.31,3.94,2.66,.62,'Closed-Loop RSSM Posterior\n'+r'$(h_t,z_t)$',fill=BLUE,hs=11);card(ax,10.25,3.94,2.91,.62,'NRCE-Certified Candidate Set\n'+r'$\{a_0,a_1,\ldots,a_M\}$',fill=SAGE,hs=11)
 arrow(ax,(8.65,3.89),(8.65,3.65));arrow(ax,(11.71,3.89),(11.71,3.65))
 box(ax,7.31,2.29,5.85,1.30,PEACH);text(ax,10.23,3.36,r'Identical shared noise keys $\xi_1,\ldots,\xi_K$ (parallel rollouts)',11,True)
 for i in range(3):
  y=2.52+i*.23;ax.plot([7.67,9.43],[y,y],c='#2563EB',lw=1.2,zorder=3);ax.plot([10.71,12.72],[y,y],c='#0F766E',lw=1.2,zorder=3);text(ax,10.08,y,r'$\xi_'+str(i+1)+'$',10.5)
 text(ax,7.51,2.91,r'$a$',11);text(ax,12.98,2.91,r'$a_0$',11)
 arrow(ax,(10.22,2.24),(10.22,2.04));box(ax,7.31,1.18,5.85,.80,BLUE)
 text(ax,10.23,1.78,'Exact-CRN Paired Value Difference',11,True)
 text(ax,10.23,1.43,r'$\widehat{\Delta V}(a,a_0)=\frac{1}{K}\sum_k[V(a;\xi_k)-V(a_0;\xi_k)],\quad\widehat{\Delta V}(a_0,a_0)=0$',11)
 arrow(ax,(10.23,1.13),(10.23,.94));box(ax,7.31,.42,5.85,.49,GOLD)
 text(ax,10.23,.665,r'$\oplus$ Bounded Cost Fusion: $C_{\mathrm{total}}(a)=C_{\mathrm{phys}}(a)+\beta\,\mathrm{clip}(-\widehat{\Delta V}/0.02,-3,3)$',10.5);save(fig,4)

def clean_json(v):
 if isinstance(v,dict):return {str(k):clean_json(x) for k,x in v.items()}
 if isinstance(v,(list,tuple,np.ndarray)):return [clean_json(x) for x in v]
 if isinstance(v,(np.integer,)):return int(v)
 if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
 return v

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--only',nargs='+',type=int,choices=range(1,13),default=list(range(1,13)));p.add_argument('--copy',action='store_true');a=p.parse_args()
 for n in a.only:globals()['fig'+str(n)]()
 mf=OUT/'trc_figures_v6_manifest.json';prior=json.loads(mf.read_text()) if mf.exists() else {}
 for k,data in [('layout_checks',AUDIT),('numeric_payload',clean_json(PAYLOAD)),('inputs_sha256',INPUTS)]:prior.setdefault(k,{}).update(data)
 prior.update(version='v6',builder_sha256=sha(__file__),figure_names=NAMES,baseline_commit='0f3635e',outputs={n+'.'+e:sha(OUT/(n+'.'+e)) for n in NAMES for e in ['png','pdf'] if (OUT/(n+'.'+e)).exists()},data_notes=['Stage 10 full frozen evaluation; cached unchanged methods retain original provenance.', 'Training curves and operator evolution are historical Stage 8/9 training evidence, not new Stage 10 training.', 'Fig. 7 uses an outcome-selected Stage 10 illustrative window; complete selection and exact replay provenance are archived. It does not establish overall superiority.', 'Null projected TTC is displayed at 10+; it is not a finite measured TTC.', 'Cartographic furniture and architecture diagrams are illustrative.', 'All unfinished vehicles remain included; censored metrics are lower bounds.'])
 mf.write_text(json.dumps(prior,indent=2,allow_nan=False)+'\n')
 if any(v[k] for v in AUDIT.values() for k in ['canvas_overflows','text_collisions','style_errors','median_artist_collisions','forbidden_text']):raise RuntimeError('Visual geometry audit failed; inspect manifest and repair before copying.')
 if a.copy:
  from scripts.verify_trc_figures_v6 import verify
  verify(sync=True)
if __name__=='__main__':main()
