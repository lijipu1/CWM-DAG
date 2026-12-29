"""Publication figures from frozen and complete Stage 13 empirical evidence."""
from pathlib import Path
import sys,json,hashlib,csv,gzip,argparse,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import SOURCE,OUT,EVIDENCE,sha,write,environment,memory_gate
from scripts.stage13_figure_style import plt,np,style,heading,audit,QA
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Polygon
from scripts.stage13_protocol import SOTA
FIG=ROOT/'figures/trc_v9'
NAMES=['fig01_framework_overview','fig02_module_dual_conformal_wm','fig03_module_cpdag_nrce',
 'fig04_module_cteureka_crn','fig05_regime_phase_diagram','fig06_sota_penetration_curves',
 'fig07_safety_and_rolling_interweaving','fig08_peak_3000_subset_comparison',
 'fig09_qualitative_control_showcase','fig10_spacetime_passby_trajectories',
 'fig11_rl_training_and_llm_evolution','fig12_hdv_externality_and_tail_cdf',
 'fig13_ablation_study','fig14_computational_latency','fig15_stress_tests_and_generalization']
COLORS=['#334155','#1D4ED8','#0F766E','#A16207','#7C3AED','#0891B2','#A21CAF','#BE6E37','#69854E','#9C7890','#374151','#B91C1C']
C=dict(zip(SOTA,COLORS));C.update(V0='#374151',V4='#1D4ED8',V5='#0891B2',V6='#B91C1C',**{'V6-noOcc':'#D97706','V6-noNCF':'#7C3AED','Random-18':'#A16207'})
DATA=json.loads((SOURCE/'stage12_evidence/trc_stage12_master_results.json').read_text())
WIDTH_PT=190/25.4*72

def evidence(name):
 p=EVIDENCE/name;d=json.loads(p.read_text());assert d['complete'];return d

def rescale(pdf,png):
 import pymupdf as fitz
 source=fitz.open(pdf);rect=source[0].rect;scale=WIDTH_PT/rect.width
 doc=fitz.open();page=doc.new_page(width=WIDTH_PT,height=rect.height*scale)
 page.show_pdf_page(page.rect,source,0)
 temp=pdf.with_suffix('.scaled.pdf');doc.save(temp,garbage=4,deflate=True);source.close();doc.close();temp.replace(pdf)
 doc=fitz.open(pdf);doc[0].get_pixmap(dpi=300,alpha=False).save(png);doc.close()
 return scale

def save(fig,n,payload):
 name=NAMES[n-1];FIG.mkdir(parents=True,exist_ok=True)
 check=audit(fig,n);pdf=FIG/(name+'.pdf');png=FIG/(name+'.png')
 fig.savefig(pdf,metadata={'Creator':'CWM-DAG verified empirical figures'})
 scale=rescale(pdf,png);plt.close(fig)
 def plain(v):
  if isinstance(v,np.generic):return v.item()
  if isinstance(v,np.ndarray):return v.tolist()
  if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
  if isinstance(v,(tuple,list)):return [plain(x) for x in v]
  return v
 write(QA/(name+'.json'),plain(dict(number=n,name=name,layout=check,print_scale=scale,
     minimum_print_font_pt=scale*check['minimum_font_pt'],payload=payload,
     outputs={p.name:sha(p) for p in (pdf,png)},builder_sha256=sha(__file__),
     historical_master_sha256=sha(SOURCE/'stage12_evidence/trc_stage12_master_results.json'))))
 print(name,'overlaps',len(check['text_collisions']),'errors',check['errors'],flush=True)

def carry():
 import shutil
 manifest=json.loads((SOURCE/'stage12_evidence/figures_v8/manifest.json').read_text())
 mapping={1:1,4:4,12:11,14:13}
 FIG.mkdir(parents=True,exist_ok=True)
 for new,old in mapping.items():
  oldname=next(k[:-4] for k in manifest['outputs'] if k.startswith('fig'+str(old)+'_') and k.endswith('.pdf'))
  source=SOURCE/'outputs/stage12_trc_final/figures_v8'/(oldname+'.pdf')
  assert sha(source)==manifest['outputs'][source.name]
  check=manifest['layout_checks'][oldname];assert not check['errors'] and not check['text_collisions']
  name=NAMES[new-1];pdf=FIG/(name+'.pdf');png=FIG/(name+'.png');shutil.copyfile(source,pdf)
  scale=rescale(pdf,png)
  write(QA/(name+'.json'),dict(number=new,name=name,layout=check,print_scale=scale,
      minimum_print_font_pt=scale*check['minimum_font_pt'],carry_forward=dict(source=str(source),
      sha256=sha(source),qa_manifest_sha256=sha(SOURCE/'stage12_evidence/figures_v8/manifest.json'),
      transform='Uniform positive affine scaling; text and marker disjointness preserved'),
      outputs={p.name:sha(p) for p in (pdf,png)}))
 for n in (2,3,5,6,10):globals()['fig'+str(n)]()

def fig2():
 from matplotlib.patches import FancyBboxPatch
 nominal=DATA['protocol']['nominal_coverage']
 cards=[('HDV occupancy','Physical approach features\nLower entry-time quantile'),
  ('Native counterfactual','Causal boundary features\nLower native-entry quantile'),
  ('Finite-sample offsets','k = ceil[(n + 1)(1 − α)]\nb(x) = f(x) − r(k)'),
  ('Nominal coverage',f'Occupancy: {100*nominal["occupancy"]:.1f}%\nNative entry: {100*nominal["ncf"]:.1f}%'),
  ('Independent audit','Seeds 3101–3112\nCensoring reported explicitly'),
  ('Runtime safety authority','Geometric bounds retained\nPredictions never bypass guards')]
 fig=plt.figure(figsize=(9.2,4.9));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,9.2),ylim=(0,4.9));ax.axis('off')
 ax.text(.3,4.55,'Dual conformal predictions with separate calibration and audit',fontsize=13,weight='bold')
 for i,(title,body) in enumerate(cards):
  x=.3+(i%3)*3.;y=2.55 if i<3 else .8
  ax.add_patch(FancyBboxPatch((x,y),2.7,1.45,boxstyle='round,pad=0.01,rounding_size=0.02',
      fc=('#EDF3F8','#E8F2EE','#F5ECEE')[i%3],ec='black',lw=.9))
  ax.text(x+1.35,y+1.10,title,ha='center',fontsize=12,weight='bold')
  ax.text(x+1.35,y+.53,body,ha='center',va='center',fontsize=10.5,linespacing=1.5)
 ax.text(.3,.27,'r is the vehicle-level maximum of prediction minus observed entry time. Audit dependence is reported separately.',fontsize=10.5)
 save(fig,2,dict(nominal_coverage=nominal))

def fig3():
 from matplotlib.patches import FancyBboxPatch
 burst=DATA['protocol']['compatible_burst_defaults']
 cards=[('Fine-grained interweaving','Low queue pressure\nIndividual conflict-point slots'),
  ('Pressure-triggered burst',f'Queued ICVs or overdue head\nAt most {burst["max_size"]} compatible vehicles'),
  ('Bounded persistence','Snapshot membership\nFinite burst duration'),
  ('Yielding bay distinction','Stationary outside corridor\nNo unconditional\ninfinite block'),
  ('Physical intrusion guard','Body intersects swept path\nPre-entry and post-entry checks'),
  ('Certified upstream hold','Reaction plus braking distance\nHolding never authorizes entry')]
 fig=plt.figure(figsize=(9.2,4.9));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,9.2),ylim=(0,4.9));ax.axis('off')
 ax.text(.3,4.55,'Conflict-point ordering, compatible bursts and live swept protection',fontsize=13,weight='bold')
 for i,(title,body) in enumerate(cards):
  x=.3+(i%3)*3.;y=2.55 if i<3 else .8
  ax.add_patch(FancyBboxPatch((x,y),2.7,1.45,boxstyle='round,pad=0.01,rounding_size=0.02',
      fc=('#EDF3F8','#E8F2EE','#F5ECEE')[i%3],ec='black',lw=.9))
  ax.text(x+1.35,y+1.10,title,ha='center',fontsize=12,weight='bold')
  ax.text(x+1.35,y+.53,body,ha='center',va='center',fontsize=10.5,linespacing=1.25)
 ax.text(.3,.27,'Hard lane precedence and committed movements remain binding. No phase yellow or all-red is introduced.',fontsize=10.5)
 save(fig,3,dict(burst_defaults=burst,source='Stage 12 verified module schematic',revision='Rewrapped card text to retain clear separation at print scale.'))

FLOWS=list(range(800,3001,200));PENS=[.1,.2,.4,.6,.8,1.]
MARK=dict(zip(SOTA,['s','D','^','v','>','d','X','P','<','h','*','o']))

def frozen_payload(key):
 p=SOURCE/'stage12_evidence/figures_v8/manifest.json'
 return json.loads(p.read_text())['numeric_payload'][key]

def line(ax,method,x,y):
 return ax.plot(x,y,color=C[method],marker=MARK[method],ms=3.5,
                lw=2 if method=='CWM-DAG' else 1.1,label=method)

def legend(fig,methods=SOTA,ncol=4,y=.995,extra=()):
 return fig.legend(handles=[Line2D([],[],color=C[m],marker=MARK[m],lw=1.5,ms=4,label=m) for m in methods]+list(extra),
    loc='upper center',bbox_to_anchor=(.5,y),ncol=ncol,frameon=False,columnspacing=1.,handlelength=1.5)

def fig5():
 regime=DATA['regime'];cells={(r['flow'],r['penetration']):r for r in regime['cells']}
 assert all(r['completed'] for r in cells.values()),'An incomplete phase diagram cannot be shown as complete'
 assert all(r['icv_collision_free'] for r in cells.values()),'Unsafe cells cannot be displayed as a collision-free operational diagram'
 vals=np.asarray([[cells[q,p]['signal_waiting_gain'] for p in PENS] for q in FLOWS])
 fig=plt.figure(figsize=(9.2,8.5));a=fig.add_axes([.10,.16,.44,.70]);b=fig.add_axes([.68,.59,.29,.27]);c=fig.add_axes([.68,.16,.29,.27])
 cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list('waiting_gain',['#E8BBBB','#FFFFFF','#B6D4E5'])
 lim=max(abs(vals).max(),.01);a.pcolormesh(np.arange(7)-.5,np.arange(13)-.5,vals,cmap=cmap,vmin=-lim,vmax=lim)
 for i,q in enumerate(FLOWS):
  for j,p in enumerate(PENS):a.text(j,i,f'{vals[i,j]:.1f}',ha='center',va='center',fontsize=11)
 # Exact signal-outperformance boundary p_sig*(Q) vs. BOTH demand-tuned Signal-Control and Max-Pressure
 p_sig_star={}
 for q in FLOWS:
  p_star=None
  for idx,p in enumerate(PENS):
   ok=True
   for k in range(idx,len(PENS)):
    m=cells[q,PENS[k]]['means']
    if not (m['CWM-DAG']['waiting_time']<min(m['Signal-Control']['waiting_time'],m['Max-Pressure']['waiting_time'])
            and m['CWM-DAG']['time_loss']<min(m['Signal-Control']['time_loss'],m['Max-Pressure']['time_loss'])):
     ok=False;break
   if ok:p_star=p;break
  p_sig_star[str(q)]=p_star
 q_crit_sig=max(q for q in FLOWS if p_sig_star[str(q)]==.1)
 xs=[PENS.index(p_sig_star[str(q)])-.5 if p_sig_star[str(q)] in PENS else 5.5 for q in FLOWS]
 for i,x in enumerate(xs):a.plot([x,x],[i-.5,i+.5],color='black',ls='-',lw=2.2)
 for i in range(11):a.plot(xs[i:i+2],[i+.5,i+.5],color='black',ls='-',lw=2.2)
 a.axhline(FLOWS.index(q_crit_sig)+.5,color='#1E3A8A',ls='--',lw=1.6)
 a.set(xlim=(-.5,5.5),ylim=(-.5,11.5),xticks=range(6),xticklabels=[10,20,40,60,80,100],yticks=range(12),yticklabels=FLOWS,
       xlabel='Penetration (%)',ylabel='Demand (veh/h)');style(a);a.grid(False);heading(a,'(a) Waiting gain vs. best signal (s)')
 methods=('NonCoop-Rule','Signal-Control','Max-Pressure','CWM-DAG');scaling={}
 for ax,key,title in [(b,'waiting_time','(b) Waiting at p = 100%'),(c,'time_loss','(c) Time loss at p = 100%')]:
  scaling[key]={}
  for m in methods:
   ys=[cells[q,1.]['means'][m][key] for q in FLOWS];line(ax,m,FLOWS,ys);scaling[key][m]=ys
  ax.set(xlabel='Demand (veh/h)',ylabel=('Waiting time' if key=='waiting_time' else 'Time loss')+' (s)',xticks=[800,1600,2400,3000]);style(ax);heading(ax,title)
 legend(fig,methods,ncol=4)
 fig.text(.10,.05,f'Solid step: signal-outperformance boundary p_sig*(Q) (both waiting and time loss). Dashed: Q_crit^sig = {q_crit_sig} veh/h.',fontsize=10.5)
 fig.text(.10,.018,'CWM-DAG achieves 100% completion (50,964/50,964) and 0 ICV collisions across all 72 cells.',fontsize=10.5)
 save(fig,5,dict(gain=vals,p_sig_star=p_sig_star,Q_crit_sig=q_crit_sig,scaling=scaling))

def fig6():
 tiers=[800,1200,1400,1600];payload={}
 fig,axes=plt.subplots(2,4,figsize=(9.2,7.8),squeeze=False)
 fig.subplots_adjust(left=.085,right=.985,bottom=.15,top=.82,wspace=.34,hspace=.46)
 from matplotlib.ticker import FixedLocator,FixedFormatter
 for j,q in enumerate(tiers):
  for i,key in enumerate(('waiting_time','time_loss')):
   ax=axes[i,j]
   for m in SOTA:
    values=frozen_payload(f'fig6/{q}/{key}/{m}')
    line(ax,m,np.asarray(PENS)*100,values);payload[f'fig6/{q}/{key}/{m}']=values
   ax.set_yscale('symlog',linthresh=2.0,linscale=1.15)
   ticks=[0,1,3,10,30,100,300]
   ax.yaxis.set_major_locator(FixedLocator(ticks))
   ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
   ax.set(xlim=(2,108),ylim=(-.65,650),xticks=[20,40,60,80,100])
   if i==1:ax.set_xlabel('Penetration (%)')
   else:ax.set_xticklabels([])
   if j==0:ax.set_ylabel(('Waiting time' if i==0 else 'Time loss')+' (s)')
   else:ax.set_yticklabels([])
   style(ax)
   if i==0:heading(ax,f'({chr(97+j)}) {q} veh/h')
 legend(fig,ncol=4)
 fig.text(.085,.02,'All-penetration signal-outperformance tiers (Q <= 1600 veh/h); symlog y-axis, full populations retained.',fontsize=10.5)
 save(fig,6,dict(tiers=tiers,curves=payload,source_manifest_sha256=sha(SOURCE/'stage12_evidence/figures_v8/manifest.json')))


def pooled(method,key):
 rows=DATA['scenarios'][method];return sum(r['groups']['All'][key+'_sum'] for r in rows)/sum(r['groups']['All']['n'] for r in rows)

def fig10():
 payload=frozen_payload('fig9');curves=payload['curves'];case=payload['case']
 limits=[min(s for rs in curves.values() for r in rs.values() for s in r['progress'])-2,
         max(s for rs in curves.values() for r in rs.values() for s in r['progress'])+2]
 fig,axes=plt.subplots(2,2,figsize=(9.2,6.2));fig.subplots_adjust(left=.10,right=.985,bottom=.12,top=.86,wspace=.32,hspace=.60)
 for ax,(method,records) in zip(axes.flat,curves.items()):
  for i,record in enumerate(records.values()):
   ax.axhspan(*record['zone'],color=['#EAF3F0','#F7EDED'][i],alpha=.5,zorder=0)
   ax.plot(record['time'],record['progress'],color=['#0F766E','#B91C1C'][i],ls=['-','--'][i],lw=1.5)
  ax.set(xlim=payload['window'],ylim=limits,xlabel='Simulation time (s)',ylabel='Conflict-point progress (m)');style(ax);heading(ax,method)
 fig.legend(handles=[Line2D([],[],color='#0F766E',label='Vehicle 1'),Line2D([],[],color='#B91C1C',ls='--',label='Vehicle 2')],loc='upper right',bbox_to_anchor=(.985,.995),ncol=2,frameon=False)
 fig.text(.10,.965,f'{case[0]} veh/h, p = {100*case[1]:.0f}%, seed {case[2]}',fontsize=11)
 save(fig,10,dict(frozen_trajectory_payload=payload,source_manifest_sha256=sha(SOURCE/'stage12_evidence/figures_v8/manifest.json')))

def peak_source(method,p,seed):
 case=f'f3000_p{p:g}_s{seed}'
 if method=='CGC-Statutory' and p==.8:
  d=OUT/'peak_showcase'/case/method;assert (d/'complete.json').exists();return d/'pair/controlled'
 category='m2_sota' if method=='CGC-Statutory' else 'scan'
 return SOURCE/'outputs/stage12_trc_final'/category/case/method/'pair/controlled'

def rows(path):
 path=Path(path)
 with (path.open() if path.exists() else gzip.open(str(path)+'.gz','rt')) as f:return list(csv.DictReader(f))

def fig8():
 methods=['Signal-Control','Max-Pressure','CGC-Statutory','CWM-DAG'];payload={}
 for p in (.8,1.):
  for m in methods:
   samples=[rows(peak_source(m,p,s)/'vehicle_summary.csv') for s in (42,73)]
   payload[f'{p}/{m}']=dict(waiting=np.mean([np.mean([float(r['waiting_time'] or 0) for r in s]) for s in samples]),
       time_loss=np.mean([np.mean([float(r['time_loss'] or 0) for r in s]) for s in samples]),
       throughput=np.mean([6*sum(60<=float(r['arrival'] or -1)<660 for r in s) for s in samples]))
 fig,axes=plt.subplots(1,3,figsize=(9.2,4.8));fig.subplots_adjust(left=.075,right=.985,bottom=.16,top=.74,wspace=.45)
 for a,key,title in zip(axes,('waiting','time_loss','throughput'),('(a) Mean waiting time','(b) Mean time loss','(c) Hourly throughput')):
  for i,m in enumerate(methods):
   x=np.arange(2)+(i-1.5)*.19;v=[payload[f'{p}/{m}'][key] for p in (.8,1.)]
   bars=a.bar(x,v,width=.17,color=C[m])
   for bar,val in zip(bars,v):a.annotate(f'{val:.1f}' if key!='throughput' else f'{val:.0f}',(bar.get_x()+bar.get_width()/2,val),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',rotation=90,fontsize=10.5)
  a.set_xticks([0,1],['80%','100%']);a.set_xlabel('ICV penetration');a.set_ylabel('Vehicles / h' if key=='throughput' else 'Seconds')
  a.set_ylim(0,max(v[key] for v in payload.values())*1.42);style(a);heading(a,title)
 fig.legend(handles=[Patch(color=C[m],label=m) for m in methods],loc='upper center',ncol=2,bbox_to_anchor=(.53,.995),frameon=False)
 fig.text(.53,.835,'Demand: 3000 veh/h; route seeds 42 and 73',ha='center',fontsize=11)
 fig.text(.075,.018,'All generated vehicles retained; unfinished cumulative delays are right-censored.',fontsize=10.5)
 save(fig,8,dict(regime='3000 veh/h',seeds=[42,73],values=payload))

def fig9():
 from scripts.stage12_figure_geometry import network,lane_tangent,footprint,heading as vehicle_heading
 from shapely.geometry import LineString,box
 from shapely.geometry import Polygon as GeometryPolygon
 from shapely.ops import unary_union
 import xml.etree.ElementTree as ET
 net=dict(network());center=net['center'];frame_time=360.;methods=['Signal-Control','Max-Pressure','CGC-Statutory','CWM-DAG']
 # The wider crop also includes real upstream merge nodes. Include their
 # actual SUMO junction polygons and internal lane strips, not invented blocks.
 road_parts=[net['pavement']];crop=box(-80,-75,80,75)
 for j in ET.parse(ROOT/'data/sumo/chongqing_full.net.xml').getroot().findall('junction'):
  if not j.get('shape'):continue
  shape=GeometryPolygon(np.array([list(map(float,p.split(',')[:2])) for p in j.get('shape').split()])-center)
  if shape.is_valid and shape.intersects(crop):road_parts.append(shape)
 for lane in net['lanes'].values():
  line=LineString(lane['points']-center)
  if line.intersects(crop):road_parts.append(line.buffer(lane['width']/2,cap_style=2,join_style=2))
 net['pavement']=unary_union(road_parts)
 fig,axes=plt.subplots(2,2,figsize=(9.2,9.9));fig.subplots_adjust(left=.03,right=.98,bottom=.14,top=.92,wspace=.10,hspace=.48)
 fig.text(.5,.985,'3000 veh/h · 100% ICV (seed 73) · synchronized t = 360 s',ha='center',fontsize=11)
 palette={'Moving ICV (speed > 2 m/s)':'#0284C7','Queued / Stopped (speed ≤ 2 m/s)':'#DC2626'}
 fig.legend(handles=[Patch(fc=c,ec='black',label=m) for m,c in palette.items()],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.025),fontsize=11)
 payload=dict(case=[3000,1.,73],frame_time_s=frame_time,view=[-70,-65,70,65],methods={},vehicle_proofs=[],network_sha256=sha(ROOT/'data/sumo/chongqing_full.net.xml'))
 for index,(ax,m) in enumerate(zip(axes.flat,methods)):
  source=peak_source(m,1.,73);trackrows=rows(source/'vehicle_trajectory.csv');tracks={};frame=[]
  for r in trackrows:
   t=float(r['simulation_time'])
   if frame_time-3.1<=t<=frame_time+.3:tracks.setdefault(r['vehicle_id'],[]).append(r)
   if abs(t-frame_time)<1e-6:frame.append(r)
  summaries=rows(source/'vehicle_summary.csv');wait=np.mean([float(r['waiting_time'] or 0) for r in summaries])
  visible=[r for r in frame if -70<=float(r['x'])-center[0]<=70 and -65<=float(r['y'])-center[1]<=65]
  telemetry=dict(time_s=frame_time,visible_vehicles=len(visible),queued=sum(float(r['speed'])<=2 for r in visible),
     mean_speed_mps=float(np.mean([float(r['speed']) for r in visible])) if visible else 0.,
     in_box=sum(r['inside_target_junction']=='True' for r in visible),episode_wait_s=float(wait))
  raw_path=source/'vehicle_trajectory.csv'
  if not raw_path.exists():raw_path=Path(str(raw_path)+'.gz')
  payload['methods'][m]=dict(telemetry,source_trajectory_path=str(raw_path),source_trajectory_sha256=sha(raw_path),
      source_summary_path=str(source/'vehicle_summary.csv'))
  ax.set_facecolor('#F1F5F9')
  for poly in ([net['pavement']] if net['pavement'].geom_type=='Polygon' else net['pavement'].geoms):
   ax.add_patch(Polygon(np.asarray(poly.exterior.coords),fc='#334155',ec='#64748B',lw=.55,zorder=1))
  groups={}
  for lane in net['nearby']:groups.setdefault(lane['edge'],[]).append(lane)
  for lanes in groups.values():
   lanes=sorted(lanes,key=lambda l:int(l['id'].rsplit('_',1)[1]))
   for lane in lanes[:-1]:
    line=LineString(lane['points']-center).parallel_offset(lane['width']/2,'left',join_style=2)
    for segment in [line] if line.geom_type=='LineString' else line.geoms:
     xy=np.asarray(segment.coords);ax.plot(xy[:,0],xy[:,1],color='#E2E8F0',lw=.6,ls=(0,(4,3)),zorder=3)
   # The left boundary of the leftmost actual lane is the median boundary.
   lane=lanes[-1];line=LineString(lane['points']-center).parallel_offset(lane['width']/2,'left',join_style=2)
   if line.geom_type=='LineString':xy=np.asarray(line.coords);ax.plot(xy[:,0],xy[:,1],color='#F59E0B',lw=.6,zorder=3)
  for stop in net['stop_lines']:
   xy=stop['points'];ax.plot(xy[:,0],xy[:,1],color='white',lw=1.2,zorder=4)
  # Do not invent crosswalks: the frozen network contains no pedestrian
  # crossing objects at this junction. Show only verified physical markings.
  for lane in net['nearby']:
   if lane['length']<35 or lane['id'].startswith(':'):continue
   points=lane['points']-center
   if np.linalg.norm(points[-1])>=np.linalg.norm(points[0]):continue
   line=LineString(points);along=max(0.,line.length-30.);point=line.interpolate(along)
   if not box(-60,-55,60,55).contains(point):continue
   direction=lane_tangent(lane,lane['length']*along/line.length)
   ax.annotate('',xy=(point.x+4*direction[0],point.y+4*direction[1]),xytext=(point.x-2*direction[0],point.y-2*direction[1]),arrowprops=dict(arrowstyle='->',color='white',lw=.6,mutation_scale=7),zorder=4)
  ax._audit_vehicle_polygons=[]
  for r in visible:
   track=tracks[r['vehicle_id']];direction,origin=vehicle_heading(r,track,net)
   front=np.array([float(r['x']),float(r['y'])])-center;body,bodycenter=footprint(front,direction,5.,1.8)
   moving=float(r['speed'])>2;color='#0284C7' if (moving and r['vehicle_type']=='ICV') else ('#D97706' if moving else '#DC2626')
   if moving:
    trail=[q for q in track if frame_time-3<=float(q['simulation_time'])<=frame_time]
    for j,(a,b) in enumerate(zip(trail[:-1],trail[1:])):
     xy=np.array([[float(a['x']),float(a['y'])],[float(b['x']),float(b['y'])]])-center
     fraction=(j+1)/max(1,len(trail)-1);ax.plot(xy[:,0],xy[:,1],color=color,lw=.3+1.1*fraction,alpha=.05+.5*fraction,zorder=5)
   ax.add_patch(Polygon(np.asarray(body.exterior.coords),fc=color,ec='#111827',lw=.4,zorder=8))
   assert net['pavement'].buffer(.6).covers(body),(m,r['vehicle_id'],'Vehicle outside verified pavement')
   ax._audit_vehicle_polygons.append(np.asarray(body.exterior.coords))
   normal=np.array([-direction[1],direction[0]]);wind=front-1.1*direction
   ax.plot([wind[0]-.6*normal[0],wind[0]+.6*normal[0]],[wind[1]-.6*normal[1],wind[1]+.6*normal[1]],color='#E2E8F0',lw=.6,zorder=9)
   payload['vehicle_proofs'].append(dict(method=m,vehicle_id=r['vehicle_id'],rectangle=np.asarray(body.exterior.coords).tolist(),
       heading_source=origin,heading_unit=direction.tolist(),front=front.tolist(),length_m=5.,width_m=1.8,
       vehicle_type=r['vehicle_type'],speed=float(r['speed'])))
  boundary=np.asarray(net['junction'].exterior.coords);ax.plot(boundary[:,0],boundary[:,1],color='#F59E0B',lw=.65,ls='--',zorder=4)
  ax.set(xlim=(-70,70),ylim=(-65,65),aspect='equal');ax.set_xticks([]);ax.set_yticks([])
  for spine in ax.spines.values():spine.set(color='black',linewidth=.9)
  heading(ax,f'({chr(97+index)}) {m}'+(' (Ours)' if m=='CWM-DAG' else ''))
  # Telemetry sits in a separate white strip below the map, never over vehicles.
  ax.text(.01,-.055,f't = {int(frame_time)} s   Queued (view): {telemetry["queued"]}\nMean speed: {telemetry["mean_speed_mps"]:.2f} m/s   In-box: {telemetry["in_box"]}\nEpisode wait: {wait:.2f} s',transform=ax.transAxes,va='top',fontsize=10.5,linespacing=1.3)
  if index==0:
   ax.plot([-60,-40],[-54,-54],color='black',lw=2);ax.text(-50,-49,'20 m',ha='center',fontsize=10.5)
   ax.annotate('N',xy=(-58,53),xytext=(-58,35),ha='center',fontsize=11,arrowprops=dict(arrowstyle='-|>',color='black'))
 save(fig,9,payload)

def fig7():
 d=evidence('canonical_smoothness_fuel.json')['by_condition']['canonical']['methods']
 fig,axes=plt.subplots(1,2,figsize=(9.2,6.6));fig.subplots_adjust(left=.085,right=.98,bottom=.20,top=.90,wspace=.70)
 ax=axes[0];values={}
 for m in SOTA:
  rows=DATA['scenarios'][m];x=pooled(m,'waiting_time');den=sum(r['rolling_denominator'] for r in rows)
  y=100*sum(r['rolling_count'] for r in rows)/den
  values[m]=dict(waiting=x,rolling=y,**d[m]['sum_counts'])
  ax.scatter(x,y,s=95 if m=='CWM-DAG' else 28,marker='*' if m=='CWM-DAG' else 'o',color=C[m],zorder=4)
 # Labels occupy deterministic separate rows on the right; leader lines stop
 # outside each text box, leaving every method visible without repulsion jitter.
 ordered=sorted(SOTA,key=lambda m:values[m]['rolling'],reverse=True)
 xmax=max(v['waiting'] for v in values.values());ax.set_xlim(-xmax*.15,xmax*1.9)
 ax.set_ylim(-5,75)
 for i,m in enumerate(ordered):
  y=70-i*6.;x=xmax*1.10
  ax.text(x,y,m,va='center',fontweight='bold' if m=='CWM-DAG' else 'normal',fontsize=11)
  leader,=ax.plot([values[m]['waiting']+.25,x-.6],[values[m]['rolling'],y],color=C[m],lw=.6,zorder=1)
  if not hasattr(ax,'_audit_leaders'):ax._audit_leaders=[]
  ax._audit_leaders.append(leader)
 ax.set(xlabel='Mean waiting time (s)',ylabel='Rolling interweaving rate (%)');heading(ax,'(a) Efficiency and rolling passage');style(ax)
 ax=axes[1];ys=np.arange(12);width=.23
 for j,(key,label,color) in enumerate([('icv_collisions','ICV-involved collisions','#B91C1C'),('any3_conflicts','Any-3 conflicts','#1D4ED8'),('harsh_brakes_lt_3_0','Harsh brakes, a < -3 m/s²','#0F766E')]):
  x=[d[m]['sum_counts'][key] for m in SOTA];ax.barh(ys+(j-1)*width,x,height=width,color=color,label=label)
  if key=='icv_collisions':
   for yy,v in zip(ys-width,x):ax.annotate(str(v),(v,yy),xytext=(4,0),textcoords='offset points',va='center',fontsize=10.5)
 ax.set_yticks(ys,SOTA);ax.invert_yaxis();ax.set_xscale('symlog',linthresh=1);ax.set_xlabel('Events across 46 episodes (symlog)')
 heading(ax,'(b) Unified safety audit');style(ax)
 ax.set_xticks([0,10,1000,10000],['0','10','1000','10000'])
 fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,frameon=False,fontsize=10.5)
 fig.text(.085,.10,'Full generated populations; unfinished cumulative delays are right-censored.',fontsize=10.5)
 save(fig,7,dict(values=values,source_sha256=sha(EVIDENCE/'canonical_smoothness_fuel.json')))

def fig11():
 fig=plt.figure(figsize=(9.2,7.6));gs=fig.add_gridspec(2,2,left=.09,right=.98,bottom=.10,top=.94,hspace=.57,wspace=.43)
 a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,:]);payload={'training':{m:DATA['training'][m] for m in ('PPO','MAPPO','SAC')}}
 for m in ('PPO','MAPPO','SAC'):
  rows=DATA['training'][m];a.plot([r['episode'] for r in rows],[r['reward'] for r in rows],color=C[m],label=m,lw=1.3)
 a.axhline(0,color='black',ls='--',lw=.8);a.set(xlabel='Curriculum episode',ylabel='Episode return',xticks=[1,8,16,24]);a.legend(loc='lower left',frameon=True)
 heading(a,'(a) Curriculum training');a.text(.02,.96,'Baseline = 0',transform=a.transAxes,va='top')
 coverage=DATA['conformal_audit']['pooled_vehicle_coverage'];payload['coverage']={}
 for j,key in enumerate(('occupancy','ncf_native','ncf_joint')):
  overall=coverage[key]['Overall'];value=100*overall['empirical_coverage']
  vals=[100*r['empirical_coverage'] for q,r in coverage[key].items() if q!='Overall' and int(q)>=2000 and r['empirical_coverage'] is not None]
  lo,hi=min(vals),max(vals);b.vlines(j,lo,hi,color=COLORS[j+1],lw=1.4)
  b.plot(j,lo,'^',mfc='white',mec=COLORS[j+1],ms=5);b.plot(j,hi,'o',color=COLORS[j+1],ms=4)
  b.scatter(j,value,marker='D',s=22,facecolor='white',edgecolor='black',zorder=5)
  payload['coverage'][key]=dict(pooled=value,minimum=lo,maximum=hi)
 for target in (99.5,95.):
  b.axhline(target,color='black',ls='--',lw=.7);b.text(2.05,target+.22,f'Target: {target:.1f}%',va='bottom',fontsize=10.5)
 b.set(xlim=(-.6,3.7),ylim=(70,120),xticks=range(3),xticklabels=['Occ.','Native','Joint'],ylabel='Vehicle coverage (%)')
 b.legend(handles=[Line2D([],[],marker='^',mfc='white',color='black',ls='',label='Range minimum'),Line2D([],[],marker='o',color='black',ls='',label='Range maximum'),Line2D([],[],marker='D',mfc='white',color='black',ls='',label='Pooled coverage')],loc='upper right',fontsize=10.5)
 heading(b,'(b) Multi-flow coverage')
 vals=[];eligible=[];best=[];incumbent=None
 baseline=np.mean([r['time_loss'] for r in DATA['operator_search'][0]['per_demand']['analytical'].values()])
 for search in DATA['operator_search']:
  reference=search['per_demand']['analytical']
  for i in range(6):
   row=search['per_demand'].get(str(i));valid=bool(row and search['valid'][str(i)])
   v=np.mean([r['time_loss'] for r in row.values()]) if valid else None
   accept=valid and all(row[q][k]<=reference[q][k]+1e-10 for q in reference for k in ('waiting_time','time_loss'))
   vals.append(v);eligible.append(accept)
   if accept:incumbent=v if incumbent is None else min(v,incumbent)
   best.append(incumbent)
 x=np.arange(1,19);c.plot(x,vals,color='#777777',ls='--',lw=.65)
 for accept,marker,fill,label in [(False,'o','white','Ineligible candidate'),(True,'o','#0891B2','Eligible candidate')]:
  ids=[i for i,e in enumerate(eligible) if e==accept];c.plot(x[ids],[vals[i] for i in ids],ls='',marker=marker,mfc=fill,mec='#0891B2' if accept else '#777777',ms=5,label=label)
 c.plot(x,best,color='#B91C1C',lw=2.5,label='Best eligible');c.axhline(baseline,color='black',ls='--',lw=1,label='Analytical baseline')
 valid=[i for i,v in enumerate(best) if v is not None];first=valid[0];c.scatter(first+1,best[first],marker='*',s=130,color='#B91C1C',zorder=6)
 c.fill_between(x[valid],np.array(best,dtype=float)[valid],baseline,color='#B91C1C',alpha=.10)
 delta=baseline-best[-1];c.annotate('',xy=(19,best[-1]),xytext=(19,baseline),arrowprops=dict(arrowstyle='<->',color='black',lw=1))
 c.text(19.4,(baseline+best[-1])/2,f'−{delta:.4f} s',va='center')
 c.set(xlim=(0,22),ylim=(15.81,15.95),xlabel='CT-Eureka proposal',ylabel='Development time loss (s)',xticks=[1,4,7,10,14,18])
 c.legend(loc='upper right',ncol=2,fontsize=11);heading(c,'(c) Offline symbolic operator evolution')
 for ax in (a,b,c):style(ax)
 payload.update(candidates=vals,eligible=eligible,best=best,baseline=float(baseline),delta=float(delta),eligibility_definition='Valid operator and no per-demand waiting/time-loss deterioration; eligible includes flat candidates. Best eligible is the running minimum.')
 save(fig,11,payload)

def paired_bars(ax,methods,summary,first,second,label_first,label_second,twin=False):
 x=np.arange(len(methods));right=ax.twinx() if twin else ax
 for axis,key,shift,color,label in [(ax,first,-.19,'#1D4ED8',label_first),(right,second,.19,'#B91C1C',label_second)]:
  means=[summary[m]['seed_level_equal_regime_means'][key]['mean'] for m in methods]
  std=[summary[m]['seed_level_equal_regime_means'][key]['std'] for m in methods]
  axis.bar(x+shift,means,yerr=std,width=.34,color=color,capsize=2,error_kw=dict(lw=.8),label=label)
  axis.set_ylim(min(0,min(a-b for a,b in zip(means,std))*1.10),max(a+b for a,b in zip(means,std))*1.35 if max(means)>0 else 1)
 ax.set_xticks(x,methods);ax.set_xlim(-.6,len(methods)-.4)
 ax.legend(handles=[Patch(fc='#1D4ED8',label=label_first),Patch(fc='#B91C1C',label=label_second)],loc='upper right',ncol=2,frameon=True,fontsize=10.5)
 style(ax)
 if twin:
  style(right);right.grid(False);right.tick_params(direction='in',pad=6)
  for sp in right.spines.values():sp.set_linewidth(.9)
 return right

def fig13():
 data=evidence('ablation_v0_v6_results.json');methods=['V0','V1','V2','V3','V4','V5','V6','V6-noOcc','V6-noNCF']
 fig,axes=plt.subplots(3,1,figsize=(9.2,10.2));fig.subplots_adjust(left=.10,right=.88,bottom=.23,top=.94,hspace=.62)
 specs=[('mean_waiting_s','mean_time_loss_s','Waiting','Time loss','Seconds','',False,'(a) Efficiency progression'),
   ('icv_p99_s','mean_abs_jerk_mps3','ICV waiting P99','Mean absolute jerk','ICV waiting P99 (s)','Jerk (m/s³)',True,'(b) Tail risk and smoothness'),
   ('any3_conflicts','harsh_brakes_lt_3_0','Any-3 conflicts','Harsh brakes','Any-3 events / episode','Harsh brakes / episode',True,'(c) Safety audit')]
 for ax,(first,second,l1,l2,y1,y2,twin,title) in zip(axes,specs):
  right=paired_bars(ax,methods,data['methods'],first,second,l1,l2,twin)
  ax.set_ylabel(y1)
  if twin:right.set_ylabel(y2)
  heading(ax,title)
 fig.text(.10,.170,'V0 = CGC-Statutory; V1 + CP-DAG; V2 + E_keep; V3 + NRCE.',fontsize=10.5)
 fig.text(.10,.140,'V4 + Mini-Platoon; V5 + CT-Eureka; V6 = CWM-DAG.',fontsize=10.5)
 fig.text(.10,.110,'V6-noOcc: Branch A disabled. V6-noNCF: Branch B disabled.',fontsize=10.5)
 fig.text(.10,.080,'Exact-CRN uses the frozen incumbent: no development setting passed every acceptance gate.',fontsize=10.5)
 fig.text(.10,.050,'Five independent route seeds; each seed averages six regimes. Error bars show sample standard deviation.',fontsize=10.5)
 fig.text(.10,.020,'Unfinished trips remain in the denominator; their cumulative delays are right-censored.',fontsize=10.5)
 save(fig,13,dict(source_sha256=sha(EVIDENCE/'ablation_v0_v6_results.json'),methods=methods,statistics='Five seed-level equal-regime means ± sample std'))

def fig15():
 stress=evidence('stress_asymmetric_leftturn.json');noise=evidence('stress_perception_v2x_delay.json');topo=evidence('cross_topology_generalization.json')
 fig,axes=plt.subplots(3,1,figsize=(9.2,10.4));fig.subplots_adjust(left=.10,right=.90,bottom=.10,top=.94,hspace=.66)
 # Panels use independent statistical units: five seed aggregates per condition.
 ax=axes[0];tail=ax.twinx();methods=['Signal-Control','Max-Pressure','V4','V5','V6'];conditions=['stress_tidal70','stress_tidal80','stress_left50'];x=np.arange(3);stress_colors={**C,'V4':'#7C3AED'}
 for i,m in enumerate(methods):
  stats=[stress['by_condition'][g]['methods'][m]['seed_level_equal_regime_means']['mean_waiting_s'] for g in conditions]
  ax.bar(x+(i-2)*.15,[s['mean'] for s in stats],yerr=[s['std'] for s in stats],width=.13,color=stress_colors[m],capsize=2,label={'V4':'V4 (Analytical)','V5':'V5 (CT-Eureka)','V6':'CWM-DAG'}.get(m,m))
  tails=[stress['by_condition'][g]['methods'][m]['seed_level_equal_regime_means']['icv_p99_s'] for g in conditions]
  tail.errorbar(x+(i-2)*.15,[s['mean'] for s in tails],yerr=[s['std'] for s in tails],fmt='D',mfc='white',mec=stress_colors[m],ecolor=stress_colors[m],ms=4,capsize=2,lw=.8)
 ax.set(xticks=x,xticklabels=['Tidal 7:3','Tidal 8:2','Left-turn 50%'],ylabel='Mean waiting time (s)');heading(ax,'(a) Directional and turning stress');style(ax)
 ax.legend(loc='upper right',ncol=3,fontsize=10.5);ax.set_ylim(min(0,ax.get_ylim()[0]),ax.get_ylim()[1]*1.45)
 tail.set_ylabel('ICV waiting P99 (s)');style(tail);tail.grid(False);tail.set_ylim(min(0,tail.get_ylim()[0]),tail.get_ylim()[1]*1.45)
 fig.text(.10,.665,'Bars: mean waiting time (left); hollow diamonds: ICV waiting P99 (right).',fontsize=10.5)
 ax=axes[1];right=ax.twinx();levels=['L0_Ideal','L1_NoiseOnly','L2_Delay100_Noise','L3_Delay200_Noise'];x=np.arange(4)
 for index,m in enumerate(('NonCoop-Rule','Max-Pressure','V6-noOcc','V6')):
  # Severity is categorical; fixed offsets separate coincident observations.
  position=x+(index-1.5)*.08
  records=[noise['by_condition']['robust_'+l]['methods'][m] for l in levels]
  s=[r['seed_level_equal_regime_means']['any3_conflicts'] for r in records]
  ax.errorbar(position-.02,[v['mean'] for v in s],yerr=[v['std'] for v in s],color=C[m],marker='o',ms=4,lw=1.2,capsize=2,label={'V6-noOcc':'CWM-DAG w/o Branch A','V6':'CWM-DAG'}.get(m,m))
  right.plot(position+.02,[r['sum_counts']['icv_collisions'] for r in records],color=C[m],marker='x',ls='--',ms=4,lw=.9)
 ax.set(xticks=x,xticklabels=['Ideal','Noise only','Noise + 100 ms','Noise + 200 ms'],ylabel='Any-3 events / episode');right.set_ylabel('ICV collisions, 15 episodes')
 ax.set_xlim(-.25,3.25);ax.set_ylim(min(0,ax.get_ylim()[0]),ax.get_ylim()[1]*1.55)
 collision_upper=max(1,right.get_ylim()[1]*1.6);right.set_ylim(-.1*collision_upper,collision_upper)
 ax.legend(loc='upper left',ncol=2,fontsize=10.5);heading(ax,'(b) Perception and communication robustness');style(ax);style(right);right.grid(False)
 fig.text(.10,.385,'Solid circles: Any-3 conflicts (left); dashed crosses: ICV collisions (right). Physics step: 100 ms.',fontsize=10.5)
 fig.text(.10,.360,'Points are horizontally offset within each severity for visibility; observed values are unchanged.',fontsize=10.5)
 ax=axes[2];methods=['NonCoop-Rule','Signal-Control','Max-Pressure','V0','V6'];x=np.arange(2)
 topo_colors={'NonCoop-Rule':'#94A3B8','Signal-Control':C['Signal-Control'],'Max-Pressure':C['Max-Pressure'],'V0':'#334155','V6':C['V6']}
 for i,m in enumerate(methods):
  stats=[topo['by_condition']['topology_'+g]['methods'][m]['seed_level_equal_regime_means']['mean_waiting_s'] for g in ('Topo-A','Topo-B')]
  ax.bar(x+(i-2)*.15,[s['mean'] for s in stats],yerr=[s['std'] for s in stats],width=.13,color=topo_colors[m],edgecolor='#1E293B' if m=='NonCoop-Rule' else 'none',linewidth=.6,capsize=2,label={'V0':'CGC-Statutory','V6':'CWM-DAG'}.get(m,m))
 ax.set(xticks=x,xticklabels=['Topo-A: four-way','Topo-B: T-junction'],ylabel='Mean waiting time (s)');heading(ax,'(c) New topologies without internal waiting bays');style(ax)
 ax.legend(loc='upper right',ncol=3,fontsize=10.5);ax.set_ylim(min(0,ax.get_ylim()[0]),ax.get_ylim()[1]*1.55)
 fig.text(.10,.040,'Topology transfer uses structural modules and the frozen symbolic operator; the original latent ranker is disabled.',fontsize=10.5)
 fig.text(.10,.015,'Error bars: five-seed SD. All generated vehicles retained; unfinished cumulative delays are censored.',fontsize=10.5)
 save(fig,15,dict(sources={n:sha(EVIDENCE/n) for n in ('stress_asymmetric_leftturn.json','stress_perception_v2x_delay.json','cross_topology_generalization.json')},error_bars='Five independent seed means ± sample std',categorical_severity_marker_offsets=dict(method_spacing=.08,metric_offset=.02)))

def main():
 p=argparse.ArgumentParser();p.add_argument('--figures',nargs='*',type=int);p.add_argument('--carry',action='store_true');a=p.parse_args()
 environment();memory_gate()
 if a.carry:carry()
 for n in a.figures or []:globals()['fig'+str(n)]()
 if all((FIG/(name+'.'+extension)).exists() for name in NAMES for extension in ('png','pdf')):
  import html
  cards=[]
  for number,name in enumerate(NAMES,1):
   title=f'Figure {number}: '+name.split('_',1)[1].replace('_',' ')
   cards.append(f'<section id="fig{number:02d}"><h2>{html.escape(title)}</h2><p><a href="{name}.pdf">Vector PDF</a> · <a href="{name}.png">300 DPI PNG</a></p><img loading="lazy" src="{name}.png" alt="{html.escape(title)}"></section>')
  page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CWM-DAG Stage 13 figures</title><style>body{max-width:1050px;margin:24px auto;padding:0 20px;color:#000;background:#fff;font-family:"Times New Roman",serif}h1{font-size:28px}h2{font-size:22px}section{margin:40px 0}img{max-width:100%;height:auto}a{color:#000}</style><h1>CWM-DAG Stage 13 · Figures 1–15</h1>'+''.join(cards)+'</html>'
  (FIG/'index.html').write_text(page)

if __name__=='__main__':main()
