"""Eight data-derived TRC figures, vector PDF and 300 dpi PNG; no synthetic outcomes."""
from pathlib import Path
import sys,json,re,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import SOTA,ABLATIONS,EVIDENCE,write
from scripts.stage9_metrics import folder,read_rows,geometry
PREVIEW='--preview' in sys.argv
F=ROOT/('.runtime_tmp/stage9_figure_preview' if PREVIEW else 'paper_trc/figures');F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
COLORS=['#333333','#D55E00','#0072B2','#CC79A7','#009E73','#56B4E9','#E69F00','#777777','#882255','#AA2222']
STYLE=['-','--','-.',':','--','-.',':','--','-.','-']
MARK=['o','s','^','v','D','P','X','<','>','*']
SHORT=['NonCoop-Rule','VTL-Phase','FCFS-AIM','VP-DFST','PPO','MAPPO','SAC','Dreamer Actor','CGC-Statutory','Ours']

def save(fig,name):
    if PREVIEW:fig.text(.5,.005,'PREVIEW: INCOMPLETE BENCHMARK',ha='center',color='#AA2222',fontsize=8)
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)

def framework():
    fig,ax=plt.subplots(figsize=(11.2,6));ax.set(xlim=(0,11),ylim=(0,6));ax.axis('off')
    def box(x,y,w,h,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.12',facecolor=color,edgecolor='#394555',linewidth=1.1))
        ax.text(x+w/2,y+h-.24,title,ha='center',va='top',fontsize=11,fontweight='bold')
        ax.text(x+w/2,y+h-.68,body,ha='center',va='top',fontsize=9.5,linespacing=1.35)
    def arrow(x,y,u,v):ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=14,color='#394555',linewidth=1.3))
    box(.2,4.55,10.6,1.1,'OFFLINE: causal-trace LLM symbolic discovery','Training pairs: fork / propagation / gap cliff / lock-in   |   AST checks + bounded grammar   |   Frozen operator','#EAE4F1')
    box(.2,2.35,3.05,1.55,'Observed mixed traffic','ICV authority mask\nHDV statutory autonomy\nLane paths + swept geometry','#E1EDF4')
    box(4.,2.35,3.1,1.65,'H-CPDAG: online control','Differentiated ROW / core subgraphs\nConflict-point bilateral timing\nPre-commitment + two-regime NRCE','#E0F0E9')
    box(7.85,2.35,2.95,1.55,'Predictive support','HDV occupancy + NCF\nConformal fixed assets\nCRN RSSM: 3.2 s horizon','#F8EBD4')
    box(3.45,.35,4.2,1.1,'Physical validation and execution','Occupancy, swept footprint and hold guards\nICV commands; complete failure accounting','#F0F0F0')
    arrow(3.4,3.15,3.85,3.15);arrow(7.7,3.15,7.25,3.15);arrow(5.5,4.4,5.5,4.15);arrow(5.5,2.2,5.5,1.6)
    ax.text(.2,.6,'NonCoop-Rule\nIndependent statutory driving\nat every penetration, including 100%',fontsize=9,va='center')
    ax.text(8.05,.6,'No online LLM call\nNo online native trajectory\nAll safety checks retained',fontsize=9,va='center')
    save(fig,'fig1_framework_overview')

def main():
    framework();data=json.loads((EVIDENCE/'trc_master_results.json').read_text());assert data['complete'] or PREVIEW
    tables=data['tables'];sc=data['scenarios'];pens=[.1,.2,.4,.6,.8,1.]
    fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True)
    for c,flow in enumerate((800,1200,1400)):
        for k,m in enumerate(SOTA):
            for r,metric in enumerate(('waiting_time','time_loss')):
                values=[]
                for p in pens:
                    rs=[x for x in sc[m] if x['case'][0]==flow and x['case'][1]==p]
                    n=sum(x['groups']['ICV']['n'] for x in rs)
                    values.append(sum(x['groups']['ICV'][metric+'_sum'] for x in rs)/n if n else np.nan)
                axs[r,c].plot(np.array(pens)*100,values,color=COLORS[k],ls=STYLE[k],marker=MARK[k],ms=4,lw=2 if m=='Ours' else 1.2,label=SHORT[k])
                axs[r,c].set_yscale('symlog',linthresh=1.);axs[r,c].grid(alpha=.2)
        axs[0,c].set_title(f'{flow} veh/h');axs[1,c].set_xlabel('ICV penetration (%)')
    axs[0,0].set_ylabel('ICV waiting time (s)');axs[1,0].set_ylabel('ICV time loss (s)')
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,loc='lower center',bbox_to_anchor=(.5,-.015))
    fig.suptitle('Paired frozen demand; linear scale below 1 s, logarithmic above\nVTL: diagnostic replay; incomplete trips are censored',fontsize=11)
    fig.tight_layout(rect=(0,.09,1,.98));save(fig,'fig2_sota_penetration_curves')
    if not PREVIEW or (EVIDENCE/'metrics/f1400_p1_s42/VTL-Phase.json').exists():trajectories(data)
    fig,axs=plt.subplots(1,3,figsize=(12,4.4))
    for ax,key,title in zip(axs,('rolling_pct','critical_conflicts','icv_collisions'),('Rolling passage (%)','Critical encounters: TTC or PET','ICV-involved collisions')):
        ax.bar(np.arange(10),[tables[m]['Overall'][key] for m in SOTA],color=COLORS)
        ax.set_title(title);ax.set_xticks(range(10),SHORT,rotation=65,ha='right');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();save(fig,'fig4_safety_and_rolling_interweaving')
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.7))
    for k,m in enumerate(SOTA):
        vals=[]
        for p in pens[:-1]:
            rs=[x for x in sc[m] if x['case'][1]==p];n=sum(x['groups']['HDV']['n'] for x in rs)
            vals.append(sum(x['groups']['HDV']['time_loss_delta']*x['groups']['HDV']['n'] for x in rs)/n)
        axs[0].plot(np.array(pens[:-1])*100,vals,label=SHORT[k],color=COLORS[k],ls=STYLE[k],marker=MARK[k],ms=4)
    axs[0].axhline(0,color='black',lw=.7);axs[0].set(xlabel='ICV penetration (%)',ylabel='HDV time-loss delta (s)',title='(a) Externality vs NonCoop-Rule');axs[0].set_yscale('symlog',linthresh=.5)
    for metric,color in [('time_loss','#0072B2'),('waiting_time','#D55E00')]:
        values=np.sort([v for r in sc['Ours'] for v in r['groups']['ICV'][metric+'_deltas']]);y=np.arange(1,len(values)+1)/len(values)
        axs[1].plot(values,y,color=color,label=metric.replace('_',' '))
        for q in (.5,.9,.95,.99):axs[1].scatter(np.quantile(values,q),q,color=color,s=15)
    axs[1].axvline(0,color='black',lw=.7);axs[1].set(xlabel='Paired single-ICV delta (s)',ylabel='Empirical cumulative probability',title='(b) Ours: full distribution and tails');axs[1].legend(loc='lower right')
    quantiles=tables['Ours']['Overall']['ICV']
    qtext='Paired delta quantiles (s)\nTime loss / waiting time\n'+ '\n'.join(f"P{q}: {quantiles['time_loss_delta_quantiles'][str(q)]:+.2f} / {quantiles['waiting_time_delta_quantiles'][str(q)]:+.2f}" for q in (50,90,95,99))
    axs[1].text(.04,.77,qtext,transform=axs[1].transAxes,fontsize=8,va='top',linespacing=1.5)
    axs[1].text(.04,.23,'Negative delta = improvement',transform=axs[1].transAxes,fontsize=8)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,loc='lower center',bbox_to_anchor=(.5,-.02));fig.tight_layout(rect=(0,.14,1,1));save(fig,'fig5_hdv_externality_and_tail_cdf')
    fig,axs=plt.subplots(2,3,figsize=(11.5,6.5));labels=['A0','A1','A2','A3','A4','A5','A6','NoOcc']
    metrics=[('time_loss','ICV time loss (s)'),('waiting_time','ICV wait (s)'),('rolling_pct','Rolling passage (%)'),('critical_conflicts','Critical encounters'),('icv_collisions','ICV-involved collisions')]
    for ax,(metric,title) in zip(axs.flat,metrics):
        vals=[tables[m]['Overall']['ICV'][metric] if metric in ('time_loss','waiting_time') else tables[m]['Overall'][metric] for m in ABLATIONS]
        ax.bar(range(8),vals,color=['#999999','#56B4E9','#0072B2','#009E73','#E69F00','#CC79A7','#AA2222','#D55E00']);ax.set_xticks(range(8),labels,fontsize=9);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        if metric=='icv_collisions':ax.set_yticks(range(int(max(vals))+1))
    axs[1,2].axis('off');axs[1,2].text(0,.95,'A0  Statutory CGC\nA1  1D courtesy\nA2  CP-DAG, no NRCE\nA3  Two-regime NRCE\nA4  Random operator\nA5  Causal-trace operator\nA6  Add latent scorer\nNoOcc  Remove occupancy WM',va='top',linespacing=1.6)
    fig.tight_layout();save(fig,'fig6_ablation_study')
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for i,m in enumerate(('PPO','MAPPO','SAC')):
        rs=[json.loads(p.read_text()) for p in sorted((EVIDENCE/'rl_training'/m).glob('episode_*.json'))]
        axs[0].plot([r['episode'] for r in rs],[r['reward'] for r in rs],label=m,color=COLORS[4+i],marker='o',ms=3)
    axs[0].set(xlabel='Real SUMO training episode',ylabel='Online episode reward',title='(a) Fresh RL training')
    for boundary in (8.5,16.5):axs[0].axvline(boundary,color='gray',ls=':',lw=.7)
    axs[0].text(.04,.96,'Repeated eight-case curriculum',transform=axs[0].transAxes,fontsize=8,va='top')
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='lower center',bbox_to_anchor=(.18,.005))
    losses=json.loads((ROOT/'stage8_evidence/all_update_losses.json').read_text());v=np.array([r['metrics']['opt/loss'] for r in losses]);n=32
    axs[1].plot(np.arange(len(v)),v,color='#56B4E9',alpha=.35,lw=.5)
    axs[1].plot(np.arange(n-1,len(v)),np.convolve(v,np.ones(n)/n,mode='valid'),color='#0072B2')
    axs[1].set(xlabel='Final-branch CUDA update',ylabel='Joint model training loss',title='(b) Stage 8 adaptation');axs[1].text(.03,.04,'Parent checkpoint retained\nInterrupted branch excluded here',transform=axs[1].transAxes,fontsize=8)
    evo=json.loads((ROOT/'stage8_evidence/evolution/llm_leaderboard.json').read_text())
    for g in (1,2,3):
        vals=[-v['icv_tl_mean_delta_s'] for k,v in evo.items() if k.startswith(f'L8_g{g}_')]
        axs[2].scatter([g]*len(vals),vals,color='#CC79A7');axs[2].plot(g,max(vals),'*',color='#AA2222',ms=10)
    axs[2].set(xlabel='Offline operator generation',ylabel='Training ICV time-loss reduction (s)',title='(c) Operator fitness');axs[2].set_xticks([1,2,3]);axs[2].text(.03,.30,'Dots: candidates; stars: generation best\nScalar view of a multi-gate selection',transform=axs[2].transAxes,fontsize=8)
    fig.tight_layout(rect=(0,.10,1,1));save(fig,'fig7_rl_training_and_llm_evolution')
    if PREVIEW and not (EVIDENCE/'latency.json').exists():return
    latency=json.loads((EVIDENCE/'latency.json').read_text())['results'];methods=list(latency)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8));vals=[sum([latency[m][str(f)]['samples_ms'] for f in (800,1200,1400)],[]) for m in methods]
    axs[0].boxplot(vals,showfliers=False,tick_labels=['VTL','FCFS','VP','PPO','MAPPO','SAC','A5','A6']);axs[0].set_yscale('log');axs[0].axhline(200,color='#AA2222',ls='--');axs[0].set(ylabel='Warm decision latency (ms)',title='(a) Median, quartiles, and whiskers')
    for f,c in zip((800,1200,1400),('#0072B2','#009E73','#D55E00')):
        axs[1].plot(range(8),[latency[m][str(f)]['p99_ms'] for m in methods],marker='o',color=c,label=f'{f} veh/h')
    axs[1].axhline(200,color='#AA2222',ls='--',label='200 ms budget');axs[1].set_yscale('log');axs[1].set_xticks(range(8),['VTL','FCFS','VP','PPO','MAPPO','SAC','A5','A6']);axs[1].set(ylabel='P99 decision latency (ms)',title='(b) Tail against control-cycle budget');axs[1].legend()
    fig.tight_layout();save(fig,'fig8_computational_latency')

def trajectories(data):
    case=(1400,1.,42);methods=['NonCoop-Rule','VTL-Phase','MAPPO','Ours']
    records={m:json.loads((EVIDENCE/'metrics'/'f1400_p1_s42'/(m+'.json')).read_text()) for m in methods}
    passage={m:{tuple(r['key']):r for r in records[m]['passages']} for m in methods}
    ledger=json.loads((folder(case,'CGC-Statutory')/'runtime/passby_passages.json').read_text())
    candidates=[]
    for u,v,a,b,i in ledger['opportunities']:
        keys=[(u,a,b,i),(v,b,a,i)];ps=[passage['Ours'].get(k) for k in keys]
        if not all(p and p['cleared'] and p['minimum_speed_mps'] is not None and p['minimum_speed_mps']>=3. for p in ps):continue
        if not all(all(passage[m].get(k) and passage[m][k]['cleared'] for k in keys) for m in methods):continue
        span=max(passage[m][k]['end'] for m in methods for k in keys)-min(passage[m][k]['begin'] for m in methods for k in keys)
        if span>120:continue
        gap=max(p['begin'] for p in ps)-min(p['end'] for p in ps)
        if gap<0:continue
        candidates.append((round(gap,6),span,min(p['begin'] for p in ps),(u,v,a,b,i)))
    if not candidates:
        # Select the first frozen opportunity; visibly show missing crossings.
        selected=ledger['opportunities'][0];rule='No pair fulfilled all illustration conditions; first frozen opportunity, missing passages shown explicitly.'
    else:selected=min(candidates)[-1];rule='Among common completed Ours-rolling pairs, minimize nonnegative Ours swept-zone clearance, then shared time span, then earliest passage; illustrative selection only.'
    u,v,a,b,i=selected;keys=[(u,a,b,i),(v,b,a,i)];g=geometry();points=[g.conflicts[(a,b)][i][0],g.conflicts[(b,a)][i][0]]
    bounds=[r[t] for m in methods for k in keys if (r:=passage[m].get(k)) for t in ('begin','end') if r[t] is not None]
    begin=min(bounds)-6 if bounds else 0;end=max(bounds)+6 if bounds else 60
    fig,axs=plt.subplots(2,4,figsize=(13,6),sharex=True)
    evidence={}
    for col,m in enumerate(methods):
        rows=read_rows(folder(case,m)/'vehicle_trajectory.csv');evidence[m]=[]
        for index,(vid,lane,point,color) in enumerate(zip((u,v),(a,b),points,('#0072B2','#D55E00'))):
            conn=g.connections[lane];t=[];progress=[];speed=[]
            for r in rows:
                if r['vehicle_id']!=vid or not begin<=float(r['simulation_time'])<=end:continue
                ln=r['lane_id'];pos=float(r['lane_position'])
                if ln in conn.internal:s=conn.offsets[conn.internal.index(ln)]+pos
                elif r['edge_id']==conn.outgoing_edge:s=conn.path_length+pos
                elif r['distance_to_stop_line']:s=-float(r['distance_to_stop_line'])
                else:continue
                now=float(r['simulation_time']);velocity=float(r['speed'])
                if t and (now-t[-1]>.2001 or abs((s-point)-progress[-1])>max(velocity,speed[-1])*.2+1.):
                    t.append(float('nan'));progress.append(float('nan'));speed.append(float('nan'))
                t.append(now);progress.append(s-point);speed.append(velocity)
            axs[0,col].plot(t,progress,color=color,label=f'ICV {index+1}');axs[1,col].plot(t,speed,color=color)
            evidence[m].append(dict(vehicle_id=vid,passage=passage[m].get(keys[index])))
        axs[0,col].axhline(0,color='gray',lw=.7);axs[0,col].set_title(f'({chr(97+col)}) {m}');axs[1,col].axhline(3,color='gray',ls=':',lw=.8);axs[1,col].set_xlabel('Simulation time (s)');axs[1,col].set_ylim(0,16)
        for row in range(2):axs[row,col].grid(alpha=.2)
        if any(not passage[m].get(k,{}).get('cleared',False) for k in keys):
            axs[0,col].text(.04,.03,'Incomplete crossing(s)',color='#AA2222',transform=axs[0,col].transAxes,fontsize=8)
        axs[0,col].set_ylim(-75,40)
    axs[0,0].set_ylabel('Front progress relative to CP (m)');axs[1,0].set_ylabel('Observed speed (m/s)');axs[0,0].legend(loc='upper left')
    fig.suptitle('Same conflicting ICVs, frozen demand, 1400 veh/h, 100% ICV, seed 42\nSampled trajectories are mechanism illustrations, not continuous safety proofs',fontsize=11)
    fig.tight_layout(rect=(0,0,1,.98));save(fig,'fig3_spacetime_passby_trajectories')
    write(EVIDENCE/'figure3_selection.json',dict(case=case,opportunity=selected,selection_rule=rule,window=[begin,end],evidence=evidence))
if __name__=='__main__':main()
