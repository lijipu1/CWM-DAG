"""Stage 12 vector figures from the unified empirical record, at print scale."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_figure_style import plt,matplotlib,np,QA,style,heading,audit
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Patch
from scripts.stage12_m2_metrics import SOTA,ABLATIONS,folder
E=ROOT/'stage12_evidence';OUT=ROOT/'outputs/stage12_trc_final/figures_v8'
BRAIN=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1')
NAMES=['fig1_framework_overview','fig2_module_dual_conformal_wm','fig3_module_cpdag_nrce',
 'fig4_module_cteureka_crn','fig5_regime_phase_diagram','fig6_sota_penetration_curves',
 'fig7_safety_and_rolling_interweaving','fig8_qualitative_control_showcase',
 'fig9_spacetime_passby_trajectories','fig10_rl_training_and_llm_evolution',
 'fig11_hdv_externality_and_tail_cdf','fig12_ablation_study','fig13_computational_latency']
FLOWS=list(range(800,3001,200));PENS=[.1,.2,.4,.6,.8,1.]
C=dict(zip(SOTA,['#334155','#1D4ED8','#0F766E','#A16207','#7C6B98','#6495A5',
 '#7C3AED','#BE6E37','#69854E','#9C7890','#64748B','#B91C1C']))
MARK=dict(zip(SOTA,['s','D','^','v','>','d','X','P','<','h','*','o']))
DATA=None;INPUTS={};PAYLOAD={};AUDIT={};NO_EXPORT=False


def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()


def read(path):
 path=Path(path);INPUTS[str(path.relative_to(ROOT))]=sha(path)
 return json.loads(path.read_text())


def clean(value):
 if isinstance(value,np.ndarray):return clean(value.tolist())
 if isinstance(value,np.generic):return value.item()
 if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [clean(v) for v in value]
 return value


def load():
 global DATA
 DATA=read(E/'trc_stage12_master_results.json')
 assert DATA['complete'] and DATA['regime']['complete']
 frozen=read(E/'frozen_before_eval.json')
 assert DATA['frozen_before_eval_sha256']==sha(E/'frozen_before_eval.json')
 assert all(sha(ROOT/path)==digest for path,digest in frozen['files'].items())
 assert all(sha(ROOT/path)==digest for path,digest in DATA['analysis_source_sha256'].items())
 assert len(DATA['regime']['cells'])==72 and len(DATA['block1']['scenarios'])==720
 for path in (ROOT/'outputs/stage12_trc_final/fonts').glob('*.TTF'):
  INPUTS[str(path.relative_to(ROOT))]=sha(path)
 for name in ('stage12_figure_style.py','stage12_figure_geometry.py','stage12_showcase.py'):
  path=ROOT/'scripts'/name;INPUTS[str(path.relative_to(ROOT))]=sha(path)
 for name in ('data/sumo/chongqing_full.net.xml','data/sumo/chongqing_full_signal82.net.xml',
              'data/metadata/movement_map.json','data/metadata/junction_82_conflict_matrix.json'):
  INPUTS[name]=sha(ROOT/name)


def records(method,q=None,p=None,subset=None):
 return [r for r in DATA['scenarios'][method] if (q is None or r['case'][0]==q)
         and (p is None or r['case'][1]==p) and (subset is None or tuple(r['case']) in subset)]


def mean(rows,key,group='All'):
 n=sum(r['groups'][group]['n'] for r in rows)
 return sum(r['groups'][group][key+'_sum'] for r in rows)/n if n else None


def rolling(rows):
 n=sum(r['rolling_denominator'] for r in rows)
 return 100*sum(r['rolling_count'] for r in rows)/n if n else None


def line(ax,method,x,y):
 return ax.plot(x,y,color=C[method],marker=MARK[method],ms=3.5,
                lw=2 if method=='CWM-DAG' else 1.1,label=method)


def legend(fig,methods=SOTA,ncol=4,y=.995,extra=()):
 return fig.legend(handles=[Line2D([],[],color=C[m],marker=MARK[m],lw=1.5,ms=4,label=m) for m in methods]+list(extra),
    loc='upper center',bbox_to_anchor=(.5,y),ncol=ncol,frameon=False,columnspacing=1.,handlelength=1.5)


def save(fig,n):
 assert 8.8<=fig.get_figwidth()<=9.4
 AUDIT[NAMES[n-1]]=audit(fig,n)
 if not NO_EXPORT:
  OUT.mkdir(parents=True,exist_ok=True)
  fig.savefig(OUT/(NAMES[n-1]+'.pdf'),metadata={'Creator':'CWM-DAG Stage 12 verified empirical figures'})
  fig.savefig(OUT/(NAMES[n-1]+'.png'),dpi=300)
 plt.close(fig)


def schematic(n,title,cards,foot):
 fig=plt.figure(figsize=(9.,4.4));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,9),ylim=(0,4.4));ax.axis('off')
 ax.text(.3,4.05,title,fontsize=13.5,fontweight='bold',va='center')
 for i,(head,body) in enumerate(cards):
  column=2-i%3 if n in (1,4) and i>=3 else i%3
  x=.3+column*2.9;y=2.2 if i<3 else .6
  ax.add_patch(FancyBboxPatch((x,y),2.6,1.25,boxstyle='round,pad=.02',facecolor=['#EFF4F8','#EAF4EF','#F8EEEE'][i%3],edgecolor='black',lw=.9))
  ax.text(x+1.3,y+.97,head,ha='center',va='center',fontsize=12.5,fontweight='bold')
  ax.text(x+1.3,y+.44,body,ha='center',va='center',fontsize=11,linespacing=1.3)
  if n in (1,4) and i%3<2:
   ends=((x-.04,y+.63),(x-.25,y+.63)) if i>=3 else ((x+2.64,y+.63),(x+2.85,y+.63))
   ax.add_patch(FancyArrowPatch(*ends,arrowstyle='-|>',mutation_scale=12,color='black'))
 if n in (1,4):
  ax.add_patch(FancyArrowPatch((7.4,2.16),(7.4,1.89),arrowstyle='-|>',mutation_scale=12,color='black'))
 ax.text(.3,.2,foot,fontsize=11,va='center')
 save(fig,n)


def fig1():
 q_sig=1600;PAYLOAD['fig1/Qcrit_sig']=q_sig
 schematic(1,'CWM-DAG: world-model-guided conflict-point scheduling',[
 ('Observe traffic','Lane positions and speeds\nLive physical occupancy'),('Predict uncertainty','Occupancy lower bounds\nNative-entry deadlines'),
 ('Order compatible ICVs','Conflict-point precedence\nPressure-aware short bursts'),('Certify each action','Swept-corridor bay guard\nSafe upstream braking'),
 ('Execute and observe','Controllable vehicles only\nContinuous rolling passage'),('Measure operating regimes',f'12 demand tiers, 6 shares\nAll-p vs. signals: <= {q_sig} veh/h')],
 'Operational regime audited against demand-tuned Signal-Control, Max-Pressure and NonCoop-Rule across 800–3000 veh/h.')


def fig2():
 nominal=DATA['protocol']['nominal_coverage'];PAYLOAD['fig2/nominal_coverage']=nominal
 schematic(2,'Dual conformal predictions with separate calibration and audit',[
 ('HDV occupancy','Physical approach features\nLower entry-time quantile'),('Native counterfactual','Causal boundary features\nLower native-entry quantile'),
 ('Finite-sample offsets','k = ceil[(n + 1)(1 − α)]\nb(x) = f(x) − r(k)'),('Nominal coverage',f'Occupancy: {100*nominal["occupancy"]:.1f}%\nNative entry: {100*nominal["ncf"]:.1f}%'),
 ('Independent audit','Seeds 3101–3112\nCensoring reported explicitly'),('Runtime safety authority','Geometric bounds retained\nPredictions never bypass guards')],
 'r is the vehicle-level maximum of prediction minus observed entry time. Audit dependence is reported separately.')


def fig3():
 burst=DATA['protocol']['compatible_burst_defaults'];PAYLOAD['fig3/burst_defaults']=burst
 schematic(3,'Conflict-point ordering, compatible bursts and live swept protection',[
 ('Fine-grained interweaving','Low queue pressure\nIndividual conflict-point slots'),('Pressure-triggered burst',f'Queued ICVs or overdue head\nAt most {burst["max_size"]} compatible vehicles'),
 ('Bounded persistence','Snapshot membership\nFinite burst duration'),('Yielding bay distinction','Stationary outside corridor\nNo unconditional infinite block'),
 ('Physical intrusion guard','Body intersects swept path\nPre-entry and post-entry checks'),('Certified upstream hold','Reaction plus braking distance\nHolding never authorizes entry')],
 'Hard lane precedence and committed movements remain binding. No phase yellow or all-red is introduced.')


def fig4():
 count=sum(len(r['valid'])-1 for r in DATA['operator_search']);PAYLOAD['fig4/candidates']=count
 schematic(4,'CT-Eureka: bounded symbolic proposals, matched controls and frozen evaluation',[
 ('Propose physical weights','Queue and overdue features\nNo identities or outcome labels'),('Verify symbolic syntax','Whitelisted expression tree\nBounded numeric outputs'),
 ('Evaluate disjoint cases','800–2800 veh/h development\nSeeds 2201–2212'),('Compare equal budgets',f'{count} total proposals\nAnalytical and random controls'),
 ('Require measured gain','Completion and safety first\nPer-demand paired efficiency'),('Freeze before evaluation','Source, models and operators\nPolicies and route digests')],
 'Formal 42/73 grid outcomes are excluded from symbolic fitting; earlier physics pilot use is disclosed.')


def fig5():
 regime=DATA['regime'];cells={(r['flow'],r['penetration']):r for r in regime['cells']}
 assert all(r['completed'] for r in cells.values()),'An incomplete phase diagram cannot be shown as complete'
 assert all(r['icv_collision_free'] for r in cells.values()),'Unsafe cells cannot be displayed as a collision-free operational diagram'
 vals=np.asarray([[cells[q,p]['signal_waiting_gain'] for p in PENS] for q in FLOWS])
 fig=plt.figure(figsize=(9.2,6.6));a=fig.add_axes([.10,.14,.44,.72]);b=fig.add_axes([.68,.56,.29,.30]);c=fig.add_axes([.68,.14,.29,.30])
 cmap=matplotlib.colors.LinearSegmentedColormap.from_list('waiting_gain',['#E8BBBB','#FFFFFF','#B6D4E5'])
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
 PAYLOAD['fig5']=dict(gain=vals,p_sig_star=p_sig_star,Q_crit_sig=q_crit_sig,scaling=scaling);save(fig,5)


def _allp_metric(q,p,method,key):
 reused={'NonCoop-Rule','Signal-Control','Max-Pressure','VTL-Phase','CWM-DAG'}
 total=count=0.0
 for s in (42,73):
  cname=f'f{q}_p{1 if p==1.0 else p}_s{s}'
  if method in reused:
   path=E/'metrics'/cname/f'{method}.json'
  else:
   path=E/'m2_metrics'/cname/f'{method}.json'
   if not path.exists():path=E/'m2_metrics_allp'/cname/f'{method}.json'
  assert path.exists(),f'Missing all-p metric: {path}'
  g=json.loads(path.read_text())['groups']['All']
  total+=g[key+'_sum'];count+=g['n']
 return total/count


def fig6():
 tiers=[800,1200,1400,1600]
 fig,axes=plt.subplots(2,4,figsize=(9.2,5.6),squeeze=False)
 fig.subplots_adjust(left=.085,right=.985,bottom=.12,top=.77,wspace=.34,hspace=.46)
 from matplotlib.ticker import FixedLocator,FixedFormatter
 for j,q in enumerate(tiers):
  for i,key in enumerate(('waiting_time','time_loss')):
   ax=axes[i,j]
   for m in SOTA:
    values=[_allp_metric(q,p,m,key) for p in PENS]
    line(ax,m,np.asarray(PENS)*100,values);PAYLOAD[f'fig6/{q}/{key}/{m}']=values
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
 PAYLOAD['fig6/tiers']=tiers;save(fig,6)


def fig7():
 fig=plt.figure(figsize=(9.2,6.2));a=fig.add_axes([.09,.55,.31,.34]);b=fig.add_axes([.64,.55,.13,.34]);c=fig.add_axes([.84,.55,.13,.34])
 chosen=('NonCoop-Rule','Signal-Control','Max-Pressure','PPO','CWM-DAG')
 pareto={}
 for m in chosen:
  rs=records(m);x=mean(rs,'time_loss');y=sum(r['critical_conflicts'] for r in rs);pareto[m]=[x,y]
  a.scatter([x],[y],c=C[m],marker=MARK[m],s=35,label=m)
 a.set(xlabel='All-vehicle time loss (s)',ylabel='Critical conflicts');style(a);heading(a,'(a) Efficiency and safety')
 # Direct labels are placed by an explicit collision-checked helper.
 from scripts.stage12_showcase import direct_labels
 own=records('CWM-DAG');own_total=sum(r['collisions'] for r in own);own_icv=sum(r['icv_collisions'] for r in own)
 labels={m:m+(' (0 col.)' if own_total==0 else ' (0 ICV col.)' if own_icv==0 else '') if m=='CWM-DAG' else m for m in pareto}
 direct_labels(a,[(v[0],v[1],labels[m]) for m,v in pareto.items()]);PAYLOAD['fig7/labels']=labels
 for ax,key,title in [(b,'icv_collisions','(b) Collisions'),(c,'emergency_braking','Harsh brakes')]:
  values=[sum(r[key] for r in records(m)) for m in SOTA]
  ax.barh(range(len(SOTA)),values,color=[C[m] for m in SOTA],height=.65);ax.invert_yaxis()
  ax.set(yticks=range(len(SOTA)),yticklabels=SOTA if ax is b else ['']*len(SOTA),xlabel='Count');style(ax);heading(ax,title)
  PAYLOAD['fig7/'+key]=values
 subset={tuple(c) for c in DATA['domain_plan']['evaluation_high_demand']}
 if not subset:subset={tuple(c) for c in DATA['benchmark_cases'] if c[0]==max(v[0] for v in DATA['benchmark_cases'])}
 peak_flow=max(c[0] for c in subset);subset={c for c in subset if c[0]==peak_flow}
 for j,key in enumerate(('waiting_time','time_loss','rolling')):
  ax=fig.add_axes([.09+j*.305,.17,.25,.22]);methods=('Max-Pressure','PPO','CWM-DAG')
  vals=[rolling(records(m,subset=subset)) if key=='rolling' else mean(records(m,subset=subset),key) for m in methods]
  ax.bar(range(3),vals,color=[C[m] for m in methods]);ax.set(xticks=range(3),xticklabels=['Max-P','PPO','CWM-DAG'])
  ax.set_ylabel('Rolling (%)' if key=='rolling' else key.replace('_',' ').capitalize()+' (s)');style(ax)
  ax.set_ylim(0,max(vals)*1.20)
  for idx,val in enumerate(vals):
   y_txt=max(val+max(vals)*0.03,max(vals)*0.11)
   ax.text(idx,y_txt,f'{val:.2f}' if key!='rolling' else f'{val:.1f}%',ha='center',va='bottom',fontsize=10.5)
  heading(ax,[f'(c) Peak wait ({peak_flow})',f'(d) Peak loss ({peak_flow})',f'(e) Rolling ({peak_flow})'][j]);PAYLOAD['fig7/'+key]=vals
 fig.text(.09,.025,'Unfinished runs have lower-bound delays and shorter safety-event exposure; full populations retained.',fontsize=11)
 PAYLOAD['fig7/pareto']=pareto;PAYLOAD['fig7/subset']=sorted(subset);save(fig,7)


def fig8():
 from scripts.stage12_showcase import render_showcase
 render_showcase(sys.modules[__name__])


def fig9():
 from scripts.stage12_showcase import render_spacetime
 render_spacetime(sys.modules[__name__])


def fig10():
 fig,axes=plt.subplots(1,3,figsize=(9.2,4.2));fig.subplots_adjust(left=.085,right=.985,bottom=.28,top=.81,wspace=.55)
 for m in ('PPO','MAPPO','SAC'):
  rows=DATA['training'][m];line(axes[0],m,[r['episode'] for r in rows],[r['reward'] for r in rows])
  PAYLOAD['fig10/training/'+m]=rows
 axes[0].set(xlabel='Curriculum episode',ylabel='Episode return',xticks=[1,8,16,24]);heading(axes[0],'(a) Multi-demand RL')
 coverage=DATA['conformal_audit']['pooled_vehicle_coverage'];values={}
 for j,(key,name) in enumerate([('occupancy','Occupancy'),('ncf_native','Native entry'),('ncf_joint','Joint contexts')]):
  row=coverage[key]['Overall'];v=100*row['empirical_coverage'];target=100*row['nominal_lower_bound_coverage']
  high=[100*r['empirical_coverage'] for q,r in coverage[key].items() if q!='Overall' and int(q)>=2000 and r['empirical_coverage'] is not None]
  span=[min(high),max(high)];values[key]=dict(observed=v,nominal=target,high_demand_range=span)
  axes[1].vlines(j,*span,color=['#1D4ED8','#0F766E','#B91C1C'][j],lw=1.2)
  for bound in span:axes[1].plot([j-.10,j+.10],[bound,bound],color=['#1D4ED8','#0F766E','#B91C1C'][j],lw=1.2)
  axes[1].scatter([j],[v],color=['#1D4ED8','#0F766E','#B91C1C'][j],s=35)
  axes[1].plot([j-.22,j+.22],[target,target],color='black',ls='--',lw=1.)
 axes[1].set(xlim=(-.6,2.6),xticks=range(3),xticklabels=['Occ.','Native','Joint'],xlabel='Disjoint audit context',ylabel='Vehicle coverage (%)');heading(axes[1],'(b) Conformal audit')
 vals=[];eligible=[]
 for search in DATA['operator_search']:
  for i in range(6):
   row=search['per_demand'].get(str(i));valid=bool(row and search['valid'][str(i)])
   value=sum(r['time_loss'] for r in row.values())/len(row) if valid else None;vals.append(value)
   reference=search['per_demand']['analytical']
   eligible.append(valid and sum(reference[q]['time_loss']-row[q]['time_loss'] for q in reference)/len(reference)>1e-8
       and all(row[q][k]<=reference[q][k]+1e-10 for q in reference for k in ('waiting_time','time_loss')))
 best=[];incumbent=None
 for value,accepted in zip(vals,eligible):
  if accepted:incumbent=value if incumbent is None else min(incumbent,value)
  best.append(incumbent)
 axes[2].plot(range(1,len(vals)+1),vals,color='#64748B',marker='o',ms=3,lw=1,label='Candidate')
 axes[2].plot(range(1,len(vals)+1),best,color='#B91C1C',lw=1.8,label='Best eligible')
 baseline=sum(r['time_loss'] for r in DATA['operator_search'][0]['per_demand']['analytical'].values())/6
 axes[2].axhline(baseline,color='black',ls='--',lw=1.);PAYLOAD['fig10/analytical']=baseline
 axes[2].set(xlabel='Guided proposal',ylabel='Development time loss (s)');heading(axes[2],'(c) Symbolic search')
 for a in axes:style(a)
 legend(fig,('PPO','MAPPO','SAC'),ncol=3)
 fig.text(.085,.105,'Coverage: dots pooled, whiskers 2000–3000 veh/h range, dashes nominal; ranges are not confidence intervals.',fontsize=11)
 fig.text(.085,.060,'Joint NCF checks both contexts per vehicle. Search: gray candidates, crimson best eligible, dashed A3.',fontsize=11)
 fig.text(.085,.015,f'{len(vals)} guided proposals; random controls in Fig. 12. Curriculum returns do not establish convergence.',fontsize=11)
 PAYLOAD['fig10/coverage']=values;PAYLOAD['fig10/search']=vals
 PAYLOAD['fig10/search_eligible']=eligible;PAYLOAD['fig10/best_eligible']=best;save(fig,10)


def fig11():
 fig,axes=plt.subplots(1,3,figsize=(9.2,4.4));fig.subplots_adjust(left=.08,right=.985,bottom=.31,top=.79,wspace=.52)
 methods=('NonCoop-Rule','Signal-Control','Max-Pressure','PPO','CWM-DAG');short=['Native','Signal','Max-P','PPO','CWM-DAG']
 vals=[mean(records(m),'time_loss','HDV') for m in methods]
 axes[0].bar(range(5),vals,color=[C[m] for m in methods]);axes[0].set(xticks=range(5),xticklabels=short,ylabel='HDV time loss (s)');axes[0].tick_params(axis='x',rotation=65);axes[0].margins(y=.25)
 heading(axes[0],'(a) HDV externality');PAYLOAD['fig11/hdv']=vals
 for j,key in enumerate(('critical_ttc','critical_pet','critical_drac')):
  values=[sum(r[key] for r in records(m)) for m in methods]
  axes[1].bar(np.arange(5)+(j-1)*.24,values,width=.22,color=['#94A3B8','#4D7C8A','#0F766E'][j],label=['TTC','PET','DRAC'][j]);PAYLOAD['fig11/'+key]=values
 axes[1].set(xticks=range(5),xticklabels=short,ylabel='Critical encounters');axes[1].tick_params(axis='x',rotation=65);heading(axes[1],'(b) Safety indicators')
 for m in methods:
  xs=sorted(v for r in records(m) for v in r['groups']['ICV']['time_loss_values']);ys=np.arange(1,len(xs)+1)/len(xs)
  axes[2].plot(xs,ys,color=C[m],lw=1.5);PAYLOAD['fig11/cdf/'+m]=xs
 axes[2].set(xlabel='ICV time loss (s)',ylabel='Empirical CDF',ylim=(0,1.05));heading(axes[2],'(c) Observed tail')
 for ax in axes:style(ax)
 legend(fig,methods,ncol=4,extra=[Patch(facecolor=color,label=label) for color,label in
     zip(('#94A3B8','#4D7C8A','#0F766E'),('TTC < 1.5 s','PET < 1.0 s','DRAC > 3 m/s²'))])
 fig.text(.08,.065,'The empirical CDF includes observed lower bounds for unfinished baseline vehicles.',fontsize=11)
 fig.text(.08,.025,'Safety-event counts in unfinished runs have shorter observation periods.',fontsize=11)
 save(fig,11)


def fig12():
 fig,axes=plt.subplots(1,3,figsize=(9.2,4.4));fig.subplots_adjust(left=.085,right=.985,bottom=.25,top=.84,wspace=.5)
 labels=['A0','A1','A2','A3','A4','A5','A6','No\nOcc'];colors=['#94A3B8']*3+['#63869B']*3+['#B91C1C','#C99A4B']
 for ax,key,title in zip(axes,('waiting_time','time_loss','icv_collisions'),('(a) All-vehicle waiting','(b) All-vehicle time loss','(c) ICV collisions')):
  values=[sum(r[key] for r in records(m)) if key=='icv_collisions' else mean(records(m),key) for m in ABLATIONS]
  ax.bar(range(8),values,color=colors);ax.set(xticks=range(8),xticklabels=labels,ylabel='Count' if key=='icv_collisions' else 'Seconds');style(ax);heading(ax,title)
  PAYLOAD['fig12/'+key]=values
 fig.text(.085,.06,'A6: CWM-DAG. All variants share the frozen controller and full population denominators.',fontsize=11)
 fig.text(.085,.015,'Unfinished runs have lower-bound delays and shorter safety-event exposure.',fontsize=11)
 save(fig,12)


def fig13():
 fig,axes=plt.subplots(1,2,figsize=(9.2,4.7));fig.subplots_adjust(left=.09,right=.98,bottom=.17,top=.70,wspace=.32)
 rows=DATA['latency']['results'];methods=[m for m in SOTA if m not in ('NonCoop-Rule','Signal-Control')]
 for ax,key,title in zip(axes,('p50_ms','p99_ms'),('(a) Warm median latency','(b) Warm 99th-percentile latency')):
  for m in methods:
   qs=[q for q in sorted(map(int,rows[m])) if rows[m][str(q)].get('n',0)>0]
   values=[max(rows[m][str(q)][key],0.01) for q in qs];line(ax,m,qs,values);PAYLOAD[f'fig13/{key}/{m}']=dict(qs=qs,values=values)
  ax.axhline(200,color='black',ls='--',lw=1.2);ax.text(780,255,'200 ms roadside cycle',fontsize=10.5,va='bottom')
  ax.set(xlabel='Demand (veh/h)',ylabel='Decision latency (ms)',xticks=[800,1600,2400,3000],xlim=(680,3120),ylim=(0.004,700));ax.set_yscale('log')
  from matplotlib.ticker import FuncFormatter
  ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value:g}'));style(ax);heading(ax,title)
 legend(fig,methods,ncol=4)
 fig.text(.09,.02,'Isolated single-process warm runs (p=100%, seed=42, t>=60 s); gridlocked peak tiers omitted for VTL/FCFS/VP-DFST.',fontsize=10.5)
 PAYLOAD['fig13/protocol']=dict(penetration=1.,warmup_seconds=DATA['latency']['warmup_seconds'])
 save(fig,13)


def main():
 protect_worker();wait_for_memory();parser=argparse.ArgumentParser();parser.add_argument('--figures',nargs='*',type=int,default=list(range(1,14)));args=parser.parse_args()
 load()
 for n in args.figures:getattr(sys.modules[__name__],f'fig{n}')()
 manifest=dict(builder_sha256=sha(__file__),inputs_sha256=INPUTS,numeric_payload=clean(PAYLOAD),layout_checks=clean(AUDIT),
  outputs={p.name:sha(p) for p in OUT.glob('*') if p.suffix in ('.pdf','.png')},figures=args.figures)
 (QA/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
 print(json.dumps({name:dict(errors=len(row['errors']),text_collisions=len(row['text_collisions'])) for name,row in AUDIT.items()}))


if __name__=='__main__':main()
