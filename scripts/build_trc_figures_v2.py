#!/usr/bin/env python3
"""Rebuild the eight TRC figures from frozen, audited measurements only.

Run: python3 scripts/build_trc_figures_v2.py [--only 1 2 ...] [--copy]
The requested experiments/ path does not exist in this checkout. Its canonical
Stage 9 evidence directory is stage9_evidence/, as registered in stage9_benchmark.
No simulation, training, manuscript editing, or input-file writes occur here.
Means are vehicle weighted; event counts are sums. VTL's censored full-cohort
observations remain visible and explicitly qualified. SSM categories overlap.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.runtime_tmp/trc_figures_v2/mpl'))
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

E = ROOT / 'stage9_evidence'
OUT = ROOT / 'paper_trc/figures'
QA = ROOT / '.runtime_tmp/trc_figures_v2'
BRAIN = Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1')
DEST = BRAIN / 'scratch/trc_paper/figures'
for directory in (OUT, QA):
    directory.mkdir(parents=True, exist_ok=True)
INPUTS = {}
DERIVED = {}
BOUNDS = {}
OVERLAPS = {}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()

def track(path):
    path = Path(path).resolve()
    INPUTS[str(path)] = sha(path)
    return path

def read(path):
    return json.loads(track(path).read_text())

DATA = read(E / 'trc_master_results.json')
assert DATA['complete'] and not DATA['missing']
assert sha(E / 'trc_master_results.json') == '16c3071de17106b03363068a19ec7cbbb7df7ef567d25f568bb79f82e1063c5f'
SC = DATA['scenarios']
T = DATA['tables']
METHODS = ['NonCoop-Rule', 'VTL-Phase', 'VP-DFST', 'FCFS-AIM', 'CGC-Statutory',
           'SAC', 'MAPPO', 'PPO', 'DreamerV3-Actor', 'Ours']
COMPLETE = [m for m in METHODS if m != 'VTL-Phase']
C = dict(zip(METHODS, ['#2C3E50', '#E67E22', '#8E44AD', '#16A085', '#2E86C1',
                      '#D4AC0D', '#5DADE2', '#27AE60', '#7F8C8D', '#C0392B']))
LS = dict(zip(METHODS, ['-', '--', '-.', '--', '-.', ':', '-.', '--', ':', '-']))
MK = dict(zip(METHODS, ['s', 'D', 'v', '^', '>', 'P', 'X', 'd', '<', 'o']))
LW = dict(zip(METHODS, [2.2, 2., 1.9, 2., 1.9, 2., 1.8, 1.8, 1.8, 2.8]))
SLATE = '#2C3E50'
PENS = [.1, .2, .4, .6, .8, 1.]
FLOWS = [800, 1200, 1400]
NAMES = [
    'fig1_framework_overview', 'fig2_sota_penetration_curves',
    'fig3_spacetime_passby_trajectories', 'fig4_safety_and_rolling_interweaving',
    'fig5_hdv_externality_and_tail_cdf', 'fig6_ablation_study',
    'fig7_rl_training_and_llm_evolution', 'fig8_computational_latency']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'mathtext.fontset': 'stixsans',
    'font.size': 11, 'axes.titlesize': 13, 'axes.titleweight': 'bold',
    'axes.titlepad': 14, 'axes.labelsize': 12, 'axes.labelweight': 'bold',
    'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 10.5,
    'axes.edgecolor': SLATE, 'axes.linewidth': 1.1,
    'axes.spines.top': False, 'axes.spines.right': False,
    'text.color': SLATE, 'axes.labelcolor': SLATE, 'xtick.color': SLATE,
    'ytick.color': SLATE, 'figure.facecolor': 'white', 'axes.facecolor': '#FDFEFE',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white',
    'legend.frameon': False, 'axes.unicode_minus': False,
})

def style(ax, axis='both'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color='#E5E8E8', lw=.7, ls='--', alpha=.8)
    ax.tick_params(length=4, pad=5)

def title(ax, text):
    ax.set_title(text, loc='left')

def note(ax, text, xy=(.03, .97), color=SLATE, va='top', size=10.5):
    return ax.text(*xy, text, transform=ax.transAxes, va=va, fontsize=size,
                   color=color, linespacing=1.3, zorder=30,
                   bbox=dict(boxstyle='round,pad=.35', fc='white', ec='#DDE3E6', alpha=.96))

def curve(ax, m, x, y, **kwargs):
    return ax.plot(x, y, color=C[m], ls=LS[m], marker=MK[m], ms=5.5,
                   lw=LW[m], zorder=10 if m == 'Ours' else 3,
                   label='Ours (H-CPDAG)' if m == 'Ours' else m, **kwargs)

def legend(fig, methods=METHODS, y=.99, ncol=5):
    handles = [Line2D([], [], color=C[m], ls=LS[m], marker=MK[m], lw=LW[m],
                      label='Ours (H-CPDAG)' if m == 'Ours' else m) for m in methods]
    fig.legend(handles=handles, ncol=ncol, loc='upper center', bbox_to_anchor=(.5, y),
               columnspacing=2.0, handlelength=2.9, labelspacing=.85, fontsize=11)

def records(m, flow=None, pen=None):
    return [r for r in SC[m] if (flow is None or r['case'][0] == flow)
            and (pen is None or r['case'][1] == pen)]

def weighted(rs, metric, group='ICV'):
    n = sum(r['groups'][group]['n'] for r in rs)
    if metric.endswith('_delta'):
        return sum(r['groups'][group][metric] * r['groups'][group]['n'] for r in rs) / n
    return sum(r['groups'][group][metric + '_sum'] for r in rs) / n

def total(rs, metric):
    return sum(r[metric] for r in rs)

def completion(rs):
    return 100 * sum(r['groups']['All']['completed'] for r in rs) / sum(r['groups']['All']['n'] for r in rs)

def focused(ax, axis, knee, upper, fraction=.65, lower=0, ticks=None):
    """Continuous linear/log scale. Explicit transition; no dropped observations."""
    span = knee - lower
    logspan = np.log(upper / knee)
    def forward(x):
        x = np.asarray(x, float)
        return np.where(x <= knee, (x - lower) / span * fraction,
                        fraction + (1-fraction)*np.log(np.maximum(x, knee)/knee)/logspan)
    def inverse(y):
        y = np.asarray(y, float)
        return np.where(y <= fraction, lower + y/fraction*span,
                        knee*np.exp((y-fraction)/(1-fraction)*logspan))
    getattr(ax, f'set_{axis}scale')('function', functions=(forward, inverse))
    getattr(ax, f'set_{axis}lim')(lower, upper)
    a = ax.xaxis if axis == 'x' else ax.yaxis
    a.set_major_locator(FixedLocator(ticks or [lower, knee, upper]))
    a.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))

def save(fig, number):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Keep a machine-readable audit of all visible text against the canvas.
    outside = []
    for txt in fig.findobj(matplotlib.text.Text):
        if txt.get_visible() and txt.get_text():
            bb = txt.get_window_extent(renderer)
            if bb.width and bb.height and (bb.x0 < -1 or bb.y0 < -1 or
                bb.x1 > fig.bbox.width+1 or bb.y1 > fig.bbox.height+1):
                outside.append(txt.get_text())
    BOUNDS[NAMES[number-1]] = outside
    visible=[]
    for txt in fig.findobj(matplotlib.text.Text):
        if txt.get_visible() and txt.get_text():
            bb=matplotlib.text.Text.get_window_extent(txt,renderer)
            if bb.width and bb.height:
                visible.append((txt.get_text(),bb))
    overlaps=[]
    for idx,(label,bb) in enumerate(visible):
        for other,ob in visible[idx+1:]:
            if min(bb.x1,ob.x1)-max(bb.x0,ob.x0)>2 and min(bb.y1,ob.y1)-max(bb.y0,ob.y0)>2:
                overlaps.append([label,other])
    OVERLAPS[NAMES[number-1]]=overlaps
    name = NAMES[number-1]
    fig.savefig(OUT / (name + '.png'), dpi=300)
    fig.savefig(OUT / (name + '.pdf'), metadata={'Creator': 'Stage 9 audited figure builder v2',
                                               'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    print('Rendered', name, 'canvas overflow:', outside, flush=True)


def fig1():
    fig = plt.figure(figsize=(14, 7.6))
    ax = fig.add_axes([.015, .025, .97, .95])
    ax.set(xlim=(0, 14), ylim=(0, 7.6)); ax.axis('off')
    def box(x, y, w, h, edge=SLATE, fill='#F5F8FA'):
        p = FancyBboxPatch((x,y), w,h, boxstyle='round,pad=.06,rounding_size=.09',
                          edgecolor=edge, facecolor=fill, lw=1.2)
        ax.add_patch(p); return p
    def text(x,y,s,**kw):
        return ax.text(x,y,s,fontsize=10.5,va='top',linespacing=1.35,**kw)
    def arrow(a,b,**kw):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,
                                    lw=1.6,color=SLATE,**kw))
    box(.1,1.15,3.65,6.2,fill='#F7FAFB')
    ax.text(.3,7.14,'(a) Mixed traffic &\nrule reconstruction',fontsize=13,fontweight='bold',va='top')
    text(.3,6.52,'Unsignalized four-leg intersection')
    # Vector road, protected HDV corridor, and curved ICV paths.
    ax.add_patch(Rectangle((.45,4.9),2.95,.86,fc='#DFE5E8',ec='none'))
    ax.add_patch(Rectangle((1.51,3.85),.86,2.47,fc='#DFE5E8',ec='none'))
    ax.plot([.46,3.4],[5.33,5.33],color='white',ls='--',lw=1.2)
    ax.plot([1.94,1.94],[3.85,6.2],color='white',ls='--',lw=1.2)
    ax.add_patch(FancyBboxPatch((1.48,3.93),.44,2.28,boxstyle='round,pad=.09',
                               fc=C['Ours'],alpha=.16,ec=C['Ours'],lw=1.3))
    arrow((1.7,6.14),(1.7,4.12))
    ax.add_patch(Rectangle((1.53,5.75),.3,.4,fc=SLATE,ec='white',lw=.8))
    text(2.55,6.15,'HDV',color=SLATE,fontweight='bold')
    for verts,color in [([(.55,5.05),(1.75,5.05),(2.13,5.3),(2.13,6.15)],'#2E86C1'),
                         ([(3.25,5.6),(2.7,5.6),(2.,5.6),(1.7,5.6),(1.5,5.6),(1.5,4.8),(1.5,4.1)],C['Ours'])]:
        path=MplPath(verts,[MplPath.MOVETO]+[MplPath.CURVE4]*(len(verts)-1))
        ax.add_patch(FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=17,lw=2.8,color=color))
    text(.55,4.65,'ICV 1',color='#2E86C1',fontweight='bold')
    text(2.63,4.65,'ICV 2',color=C['Ours'],fontweight='bold')
    box(.3,2.65,3.25,.96,edge=C['Ours'],fill='#F9EAE7')
    text(.45,3.44,'ICV-HDV',fontweight='bold',color=C['Ours'])
    text(.45,3.18,'Statutory priority +\nconformal occupancy; 0 HDV commands')
    box(.3,1.4,3.25,1.0,edge='#2E86C1',fill='#EAF4FA')
    text(.45,2.22,'ICV-ICV: reciprocal pass-by',fontweight='bold',color='#2E86C1')
    text(.45,1.92,'Minimum-interference dynamic ROW\nStagger conflicting swept-zone passages')
    # Offline symbolic discovery, four connected cards.
    ax.text(4.05,7.32,'(b) Offline: causal-trace LLM discovery (CT-Eureka)',fontsize=13,fontweight='bold',va='top')
    xs=[4.08,6.53,8.98,11.43]
    heads=['Paired training\ntraces','Causal divergence\ncards','LLM symbolic\noperator evolution','AST verifier &\nbounded grammar']
    bodies=['Same-demand contrasts','Fork / propagation /\ngap cliff','Six-candidate budget','Verified expressions']
    for x,h,b in zip(xs,heads,bodies):
        box(x,5.84,2.17,1.03,edge='#8E44AD',fill='#F3EDF7')
        text(x+.12,6.72,h,fontweight='bold')
        text(x+.12,6.25,b)
    for x in xs[:-1]:arrow((x+2.23,6.36),(x+2.4,6.36))
    ax.add_patch(FancyArrowPatch((8.85,5.78),(8.85,5.05),arrowstyle='-|>',
                                mutation_scale=17,lw=2.2,ls='--',color='#8E44AD'))
    text(9.15,5.66,'Frozen closed-form operator\n0 ms online LLM latency',color='#8E44AD')
    ax.text(4.05,5.0,'(c) Online H-CPDAG: 200 ms control cycle',fontsize=13,fontweight='bold',va='top')
    modules=[
        (4.08,3.04,'Module 1: Dual conformal world models',
         r'$\widehat{\mathcal{T}}_h=[\hat{l}_h-q_\alpha,\ \hat{u}_h+q_\alpha]$'+'\nBoundary-anchored $d_i$; HDV occupancy + yielding'),
        (9.05,3.04,'Module 2: Multi-scale core-subgraph CP-DAG',
         r'Acyclic order $\pi$; bilateral $(r^*,y^*)$'+'\nClosed-form timing; zero-shift pre-commitment'),
        (4.08,1.38,'Module 3: Two-regime NRCE',
         'Upstream flexible negotiation + NCF promotion\nProximal release & swept-body hold guards'),
        (9.05,1.38,'Module 4: CRN latent RSSM tie-breaker',
         r'$\widehat{\Delta V}(a,a_0)$ with shared key $\xi$'+'\nBounded fusion of paired latent scores')]
    for x,y,h,b in modules:
        box(x,y,4.53,1.32,edge='#2E86C1' if x<5 else '#16A085',fill='#F0F7FA' if x<5 else '#EDF7F3')
        text(x+.14,y+1.12,h,fontweight='bold')
        text(x+.14,y+.72,b)
    arrow((3.82,4.0),(4.0,4.0)); arrow((8.68,3.7),(8.98,3.7))
    arrow((11.3,2.96),(11.3,2.77)); arrow((8.98,2.0),(8.68,2.0))
    arrow((6.3,3.0),(6.3,2.77))
    # Physical shield is a separate execution strip, with an explicit state return.
    box(4.08,.1,9.5,.83,edge=SLATE,fill='#F1F4F5')
    text(4.25,.76,'Physical safety shield & V2I execution',fontweight='bold')
    text(4.25,.42,'Swept-footprint & kinematic verification     →     ICV longitudinal commands')
    arrow((6.3,1.32),(6.3,.99)); arrow((11.3,1.32),(11.3,.99))
    ax.plot([4.02,1.95,1.95],[.52,.52,1.03],color=SLATE,lw=1.5)
    arrow((1.95,1.01),(1.95,1.12))
    text(.22,.42,'Closed-loop state feedback')
    save(fig,1)


def fig2():
    fig, axs = plt.subplots(3,3,figsize=(15.5,11.2))
    fig.subplots_adjust(left=.075,right=.985,top=.855,bottom=.12,hspace=.4,wspace=.23)
    legend(fig)
    for col,flow in enumerate(FLOWS):
        for row,metric in enumerate(['waiting_time','time_loss','critical_conflicts']):
            ax=axs[row,col]; style(ax)
            for m in METHODS:
                rs=[records(m,flow,p) for p in PENS]
                vals=[weighted(r,metric) if row<2 else total(r,metric) for r in rs]
                curve(ax,m,np.array(PENS)*100,vals)
                if row==2:
                    for p,y,r in zip(PENS,vals,rs):
                        if total(r,'icv_collisions'):
                            ax.scatter(p*100,y,s=115,marker='*',facecolors='none',edgecolors='#17202A',lw=1.,zorder=15)
            ax.set_xticks([10,20,40,60,80,100]);ax.set_xlim(7,104)
            if row<2:
                knee=3 if row==0 else 5
                focused(ax,'y',knee,400,.68, ticks=([0,1,2,3,10,100,400] if row==0 else [0,1,2,3,5,20,100,400]))
                ax.axhline(knee,color='#ABB2B9',lw=.9,ls=':')
            else:
                ax.set_ylim(-.8,15.2);ax.set_yticks([0,5,10,15]);ax.set_xlabel('ICV penetration (%)')
            if col==0:
                ax.set_ylabel(['Mean ICV waiting time (s)','Mean ICV time loss (s)','Critical conflicts (count)'][row])
            title(ax, f'({chr(97+row*3+col)}) '+([f'{flow} veh/h · '+['Low','Medium-high','Saturated'][col]+' demand','Time loss','Safety: TTC or PET'][row]))
        ours=weighted(records('Ours',flow,1),'waiting_time')
        note(axs[0,col],f'100% ICV · Ours {ours:.3f} s',xy=(.03,.64),color=C['Ours'])
        vtl=[weighted(records('VTL-Phase',flow,p),'waiting_time') for p in PENS]
        cp=[completion(records('VTL-Phase',flow,p)) for p in PENS]
        fig.text([.075,.387,.70][col],.895,
                 f'VTL: {min(vtl):.1f}–{max(vtl):.1f} s wait; {min(cp):.1f}–{max(cp):.1f}% complete',
                 fontsize=10.5,color=C['VTL-Phase'])
        b=[total(records(m,flow,1),'emergency_braking') for m in ['Ours','NonCoop-Rule']]
        fig.text([.075,.387,.70][col],.039,f'100% ICV · emergency brakes\nOurs {b[0]} / NonCoop {b[1]}',fontsize=10.5)
    fig.text(.075,.018,'Efficiency scale: linear below dotted divider, logarithmic above.  Safety counts: two seeds per cell.  ☆ = ICV-involved collision.',fontsize=10.5)
    save(fig,2)


def fig3():
    # Reuse the EXACT frozen pair and physical-time window of the audited figure.
    selection=read(E/'figure3_selection.json')
    case=selection['case'];u,v,a,b,i=selection['opportunity'];begin,end=selection['window']
    from scripts.stage9_metrics import geometry
    for p in ['data/sumo/chongqing_full.net.xml','data/metadata/movement_map.json',
              'data/metadata/junction_82_conflict_matrix.json','data/metadata/junction_82_conflict_zones.json']:
        track(ROOT/p)
    geom=geometry()
    methods=['NonCoop-Rule','VTL-Phase','VP-DFST','Ours']
    fig,axs=plt.subplots(2,4,figsize=(15.5,6.8),sharex=True)
    fig.subplots_adjust(left=.065,right=.985,top=.78,bottom=.14,hspace=.29,wspace=.15)
    h=[Line2D([],[],color=c,lw=2.5,label=s) for c,s in zip(['#2E86C1',C['Ours']],['Vehicle 1 · lead','Vehicle 2 · reciprocal follower'])]
    fig.legend(handles=h,loc='upper center',bbox_to_anchor=(.5,1),ncol=2,fontsize=11)
    fig.text(.5,.92,'Same frozen ICV pair · 1400 veh/h · 100% ICV · seed 42',ha='center',fontsize=11)
    titles=['NonCoop-Rule\nStatutory stop','VTL-Phase\nVirtual-red queue','VP-DFST\n1D platoon yield','Ours: H-CPDAG\nReciprocal pass-by']
    audit={}
    for col,m in enumerate(methods):
        rec=next(r for r in records(m) if r['case']==case)
        path=track(Path(rec['source'])/'vehicle_trajectory.csv')
        with path.open() as f: rows=[r for r in csv.DictReader(f) if r['vehicle_id'] in (u,v) and begin<=float(r['simulation_time'])<=end]
        passages=read(E/'metrics/f1400_p1_s42'/f'{m}.json')['passages']
        ps=[]; mins=[]; audit[m]=[]
        for vid,lane,other,color in [(u,a,b,'#2E86C1'),(v,b,a,C['Ours'])]:
            point,_,_,half,_=geom.conflicts[(lane,other)][i]
            conn=geom.connections[lane];ts=[];xs=[];vs=[]
            for r in rows:
                if r['vehicle_id']!=vid:continue
                ln=r['lane_id'];pos=float(r['lane_position'])
                if ln in conn.internal:s=conn.offsets[conn.internal.index(ln)]+pos
                elif r['edge_id']==conn.outgoing_edge:s=conn.path_length+pos
                elif r['distance_to_stop_line']:s=-float(r['distance_to_stop_line'])
                else:continue
                t=float(r['simulation_time']);velocity=float(r['speed'])
                if ts and (t-ts[-1]>.2001 or abs(s-point-xs[-1])>max(velocity,vs[-1])*.2+1):
                    ts.append(np.nan);xs.append(np.nan);vs.append(np.nan)
                ts.append(t);xs.append(s-point);vs.append(velocity)
            axs[0,col].axhspan(-half,half+5,color=color,alpha=.08,lw=0)
            axs[0,col].plot(ts,xs,color=color,lw=2.5)
            axs[1,col].plot(ts,vs,color=color,lw=2.5)
            passage=next(p for p in passages if p['key']==[vid,lane,other,i]);ps.append(passage)
            mins.append(float(np.nanmin(vs)))
            audit[m].append({'vehicle':vid,'window_min_mps':mins[-1],'passage':passage,'zone_front_bounds_m':[-half,half+5]})
        gap=max(p['begin'] for p in ps)-min(p['end'] for p in ps)
        gap_text=(f'Later follower exit\nFull gap: {gap:.1f} s' if max(p['end'] for p in ps)>end else f'Swept separation\n{gap:.1f} s')
        note(axs[0,col],gap_text,xy=(.38,.26))
        axs[1,col].text(.5,1.035,f'Minimum speed: {min(mins):.2f} m/s',transform=axs[1,col].transAxes,ha='center',fontsize=10.5,color=C[m])
        title(axs[0,col],f'({chr(97+col)}) {titles[col]}')
        axs[0,col].axhline(0,color='#AAB7B8',lw=.8)
        axs[0,col].set_ylim(-80,42);axs[0,col].set_yticks([-75,-50,-25,0,25])
        axs[1,col].axhspan(3,16,color='#27AE60',alpha=.10)
        axs[1,col].axhline(3,color='#27AE60',ls='--',lw=1.2)
        axs[1,col].set_ylim(-.4,16);axs[1,col].set_yticks([0,3,8,14])
        axs[1,col].set_xlabel('Physical time (s)')
        axs[1,col].set_xlim(begin,end);axs[1,col].set_xticks([140,150,160,170])
        for row in [0,1]:
            style(axs[row,col])
            if col:axs[row,col].tick_params(labelleft=False)
    axs[0,0].set_ylabel('Path progress (m)')
    axs[1,0].set_ylabel('Longitudinal speed (m/s)')
    fig.text(.065,.045,'Progress from conflict point; tint = swept zone.   Green speed band: rolling threshold ≥ 3 m/s.   Ours remains moving; the threshold applies inside the swept zone.',fontsize=10.5)
    DERIVED['trajectory_pair']=dict(selection=selection,verified=audit)
    save(fig,3)


def fig4():
    fig=plt.figure(figsize=(15.5,5.6))
    gs=fig.add_gridspec(1,3,left=.055,right=.95,top=.86,bottom=.19,width_ratios=[1.35,.90,1.05],wspace=.56)
    ax,bx,cx=[fig.add_subplot(gs[0,i]) for i in range(3)]
    # Separate label slots in axes coordinates, linked to exact observations.
    slots={'NonCoop-Rule':(.39,.95),'VP-DFST':(.70,.65),'PPO':(.53,.49),
           'MAPPO':(.30,.27),'DreamerV3-Actor':(.53,.13),'CGC-Statutory':(.03,.77),
           'SAC':(.03,.59),'FCFS-AIM':(.03,.40),'Ours':(.03,.12)}
    focused(ax,'x',3.5,13,.82,1.2,[1.5,2,2.5,3,5,10])
    ax.set_ylim(32,146)
    for m in COMPLETE:
        r=T[m]['Overall'];x=r['ICV']['time_loss'];y=r['critical_conflicts'];coll=r['icv_collisions']
        ax.scatter(x,y,s=55+coll*8,color=C[m],marker=MK[m],edgecolor=SLATE,lw=.8,zorder=8)
        name='Ours' if m=='Ours' else m
        ax.annotate(f'{name}\n({coll} col.)',xy=(x,y),xytext=slots[m],textcoords='axes fraction',
                    fontsize=10.5,color=C[m],va='top',fontweight='bold' if m=='Ours' else 'normal',
                    arrowprops=dict(arrowstyle='-',lw=.8,color=C[m]),zorder=9)
    ax.annotate('Better',xy=(1.28,34),xytext=(2.1,34),fontsize=10.5,color='#16A085',
                arrowprops=dict(arrowstyle='-|>',color='#16A085',lw=7,alpha=.2),va='center')
    ax.set_xlabel('Mean ICV time loss (s)');ax.set_ylabel('Critical conflicts (count)');style(ax)
    title(ax,'(a) Efficiency–safety frontier')
    order=sorted(METHODS,key=lambda m:(T[m]['Overall']['icv_collisions'],T[m]['Overall']['emergency_braking']),reverse=True)
    y=np.arange(len(order))
    vals=[T[m]['Overall']['icv_collisions'] for m in order]
    bx.barh(y,vals,color=[C[m] for m in order],height=.62)
    bx.set_yticks(y,['Ours' if m=='Ours' else m for m in order]);bx.invert_yaxis()
    bx.set_xlim(0,34);bx.set_xticks([0,10,20]);bx.set_xlabel('ICV-involved collisions')
    for yy,m,n in zip(y,order,vals):
        bx.text(n+.4,yy,str(n),va='center',fontsize=10.5,fontweight='bold')
        bx.text(34,yy,f"{T[m]['Overall']['emergency_braking']:,}",ha='right',va='center',fontsize=10.5,color=C[m])
    bx.text(1,.99,'Brakes',ha='right',va='bottom',transform=bx.transAxes,fontsize=10.5)
    title(bx,'(b) Physical safety');style(bx,'x')
    pmethods=['NonCoop-Rule','VTL-Phase','VP-DFST','PPO','SAC','CGC-Statutory','FCFS-AIM','Ours']
    vals=[weighted(records(m,pen=1),'waiting_time') for m in pmethods]
    yy=np.arange(len(pmethods))
    cx.barh(yy,vals,color=[C[m] for m in pmethods],height=.58)
    focused(cx,'x',2,35,.67,0,[0,1,2,10,30])
    cx.set_yticks(yy,pmethods);cx.invert_yaxis();cx.set_xlabel('Mean ICV waiting time (s)')
    for y,m,w in zip(yy,pmethods,vals):
        cx.annotate(f'{w:.3f}' if m=='Ours' else f'{w:.2f}',(w,y),xytext=((-5 if w>2 else 4),0),textcoords='offset points',ha='right' if w>2 else 'left',va='center',color='white' if w>2 else SLATE,fontsize=10.5,fontweight='bold' if m=='Ours' else 'normal')
        cx.text(1.04,y,str(total(records(m,pen=1),'critical_conflicts')),transform=cx.get_yaxis_transform(),va='center',fontsize=10.5,color=C[m])
    cx.text(1.025,.99,'Crit.',transform=cx.transAxes,va='bottom',fontsize=10.5)
    title(cx,'(c) 100% ICV penetration');style(cx,'x')
    v=T['VTL-Phase']['Overall']
    fig.text(.055,.065,f"VTL (off-scale in a): {v['ICV']['time_loss']:.1f} s time loss; {v['completion_pct']:.1f}% complete; {v['icv_collisions']} ICV collisions.",fontsize=10.5,color=C['VTL-Phase'])
    pvt=completion(records('VTL-Phase',pen=1))
    fig.text(.60,.065,f"100% ICV: Ours {total(records('Ours',pen=1),'icv_collisions')} collisions; NonCoop {total(records('NonCoop-Rule',pen=1),'icv_collisions')}.  VTL {pvt:.1f}% complete.",fontsize=10.5)
    fig.text(.055,.022,'Critical = TTC < 1.5 s or PET < 1.0 s.  a–b: 36 scenarios; c: six.  a,c: linear/log x axes.  Bubble area: ICV collisions.',fontsize=10.5)
    save(fig,4)


def fig5():
    fig=plt.figure(figsize=(15.5,5.2))
    gs=fig.add_gridspec(1,3,left=.06,right=.98,top=.72,bottom=.19,width_ratios=[1.1,1,1.1],wspace=.51)
    ax,bx,cx=[fig.add_subplot(gs[0,i]) for i in range(3)]
    legend(fig,y=1.01)
    for m in COMPLETE:
        curve(ax,m,np.array(PENS[:-1])*100,[weighted(records(m,pen=p),'time_loss_delta','HDV') for p in PENS[:-1]])
    ax.axhspan(-.5,0,color='#16A085',alpha=.12);ax.axhline(0,color=SLATE,lw=1)
    ax.set_yscale('symlog',linthresh=.5,linscale=1.2);ax.set_ylim(-.5,10)
    ax.set_yticks([-.5,0,.5,1,2,5,10]);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
    ax.set_xticks([10,20,40,60,80]);ax.set_xlabel('ICV penetration (%)');ax.set_ylabel('HDV time-loss delta (s)')
    vals=[weighted(records('VTL-Phase',pen=p),'time_loss_delta','HDV') for p in PENS[:-1]]
    note(ax,f'VTL: +{min(vals):.0f} to +{max(vals):.0f} s (off-scale)',xy=(.02,.98),color=C['VTL-Phase'])
    ax.text(.04,.03,'Beneficial to HDVs',transform=ax.transAxes,color='#138D75',fontsize=10.5)
    title(ax,'(a) HDV externality');style(ax)
    order=sorted(COMPLETE,key=lambda m:T[m]['Overall']['critical_any3'],reverse=True)
    y=np.arange(len(order));cols=['#2E86C1','#8E44AD','#E67E22']
    for j,(metric,c) in enumerate(zip(['critical_ttc','critical_pet','critical_drac'],cols)):
        bx.barh(y+(j-1)*.22,[T[m]['Overall'][metric] for m in order],height=.20,color=c,label=['TTC','PET','DRAC'][j])
    bx.set_yticks(y,['Ours' if m=='Ours' else m for m in order]);bx.invert_yaxis()
    bx.set_xlim(0,470);bx.set_xticks([0,100,200,300]);bx.set_xlabel('SSM events (overlapping categories)')
    for yy,m in zip(y,order):bx.text(465,yy,str(T[m]['Overall']['critical_any3']),va='center',ha='right',fontsize=10.5,color=C[m],fontweight='bold')
    bx.text(1,1.01,'Union',transform=bx.transAxes,ha='right',fontsize=10.5)
    bx.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02),handlelength=1,columnspacing=.8,fontsize=10.5)
    title(bx,'(b) Surrogate safety');style(bx,'x')
    for m in ['PPO','MAPPO','SAC','Ours']:
        vals=np.sort([v for r in records(m) for v in r['groups']['ICV']['time_loss_deltas']])
        cx.step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',color=C[m],ls=LS[m],lw=LW[m],label=m,zorder=10 if m=='Ours' else 3)
    cx.axvline(0,color=SLATE,lw=1);cx.set(xlim=(-15,25),ylim=(0,1.03),xlabel='Paired ICV time-loss delta (s)',ylabel='Empirical cumulative probability')
    cx.set_xticks([-15,-5,0,10,20]);cx.set_yticks([0,.25,.5,.75,1])
    quant=T['Ours']['Overall']['ICV']['time_loss_delta_quantiles']
    note(cx,f"Ours\nP50 {quant['50']:+.2f} s\nP95 {quant['95']:+.2f} s\nP99 {quant['99']:+.2f} s",xy=(.56,.72),color=C['Ours'])
    tails='P99 (s)\n'+'\n'.join(f"{m}: {T[m]['Overall']['ICV']['time_loss_delta_quantiles']['99']:.2f}" for m in ['SAC','MAPPO','PPO'])
    cx.text(.57,.36,tails,transform=cx.transAxes,fontsize=10.5,linespacing=1.4,va='top')
    title(cx,'(c) Paired single-ICV distribution');style(cx)
    fig.text(.06,.02,'SSM thresholds: TTC < 1.5 s; PET < 1.0 s; DRAC > 3.0 m/s².  Union counts each encounter once.  Negative delta indicates improvement.',fontsize=10.5)
    save(fig,5)


def fig6():
    keys=['A0_CGC_Statutory','A1_Courtesy_1D','A2_CPDAG_NoNRCE','A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6','A6_Full_Ours','A_NoOccWM']
    labels=['A0: Statutory CGC','A1: 1D courtesy','A2: CP-DAG (no NRCE)','A3: +Two-regime NRCE','A4: +Random op (budget=6)','A5: +Causal-trace LLM op','A6: Full H-CPDAG (Ours)','w/o Conformal occ. WM']
    colors=['#8395A4','#5DADE2','#2E86C1','#16A085','#8E44AD','#7F8C8D',C['Ours'],C['VTL-Phase']]
    fig,axs=plt.subplots(1,3,figsize=(15.5,5.4),sharey=True)
    fig.subplots_adjust(left=.225,right=.98,top=.84,bottom=.21,wspace=.22)
    for col,(metric,xlabel) in enumerate([('time_loss','Mean ICV time loss (s)'),('waiting_time','Mean ICV waiting time (s)'),('critical_conflicts','Critical conflicts (count)')]):
        ax=axs[col];y=np.arange(8)
        vals=[T[k]['Overall']['ICV'][metric] if col<2 else T[k]['Overall'][metric] for k in keys]
        ax.barh(y,vals,color=colors,height=.60)
        ax.set_yticks(y,labels);ax.set_xlabel(xlabel)
        for yy,v,c in zip(y,vals,colors):ax.text(v+(.015 if col<2 else .7),yy,f'{v:.3f}' if col<2 else str(v),va='center',fontsize=10.5,color=c,fontweight='bold')
        ax.set_xlim(*[(1.45,2.03),(0,.76),(0,85)][col]);style(ax,'x')
        if col==0:ax.set_xticks([1.5,1.7,1.9]);ax.invert_yaxis()
        if col==1:ax.set_xticks([0,.2,.4,.6])
        if col==2:
            ax.set_xticks([0,20,40,60])
            for yy,k in zip(y,keys):ax.text(84,yy,f"{T[k]['Overall']['icv_collisions']} col.",ha='right',va='center',fontsize=10.5)
        title(ax,['(a) Travel efficiency','(b) Waiting burden','(c) Conflict & collision safety'][col])
    diff=T[keys[6]]['Overall']['ICV']['time_loss']-T[keys[0]]['Overall']['ICV']['time_loss']
    removal=T[keys[7]]['Overall']['ICV']['time_loss']-T[keys[6]]['Overall']['ICV']['time_loss']
    fig.text(.225,.09,f'A6 vs A0: {diff:+.3f} s time loss',fontsize=11,color=C['Ours'],fontweight='bold')
    fig.text(.53,.09,f'Without occupancy WM: {removal:+.3f} s time loss',fontsize=11,color=C['VTL-Phase'],fontweight='bold')
    fig.text(.225,.03,'All 36 paired scenarios.  Panel a begins at 1.45 s.  Critical conflicts: TTC < 1.5 s or PET < 1.0 s.  Collision badges count ICV involvement.',fontsize=10.5)
    save(fig,6)


def fig7():
    fig,axs=plt.subplots(1,3,figsize=(15.5,4.9))
    fig.subplots_adjust(left=.065,right=.98,top=.84,bottom=.30,wspace=.33)
    ax,bx,cx=axs
    for j,m in enumerate(['PPO','MAPPO','SAC']):
        rs=sorted([read(p) for p in (E/'rl_training'/m).glob('episode_*.json')],key=lambda r:r['episode'])
        assert [r['episode'] for r in rs]==list(range(1,25))
        arr=np.array([r['reward'] for r in rs]).reshape(3,8)
        ax.fill_between([1,2,3],arr.min(axis=1),arr.max(axis=1),color=C[m],alpha=.08)
        for k,epoch in enumerate(arr):ax.scatter(k+1+np.linspace(-.10,.10,8),epoch,s=14,color=C[m],alpha=.25)
        curve(ax,m,[1,2,3],arr.mean(axis=1))
        DERIVED[m+'_epoch_rewards']={'mean':arr.mean(axis=1).tolist(),'min':arr.min(axis=1).tolist(),'max':arr.max(axis=1).tolist()}
    ax.set_xticks([1,2,3]);ax.set_xlim(.75,3.25);ax.set_xlabel('Curriculum epoch (8 episodes each)');ax.set_ylabel('Mean episode return')
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.22),columnspacing=1.1,handlelength=2)
    title(ax,'(a) GPU RL/MARL training');style(ax)
    losses=read(ROOT/'stage8_evidence/all_update_losses.json');v=np.array([r['metrics']['opt/loss'] for r in losses]);n=32
    assert len(v)==1024
    bx.plot(np.arange(1,len(v)+1),v,color='#5DADE2',alpha=.28,lw=.65)
    bx.plot(np.arange(n,len(v)+1),np.convolve(v,np.ones(n)/n,'valid'),color='#2E86C1',lw=2.5)
    bx.set_xlabel('CUDA adaptation update');bx.set_ylabel('Joint model loss');bx.set_xlim(0,1024);bx.set_xticks([0,256,512,768,1024])
    note(bx,'Parent checkpoint retained\nStrict validation gating',xy=(.06,.95))
    title(bx,'(b) World-model adaptation');style(bx)
    evo=read(ROOT/'stage8_evidence/evolution/llm_leaderboard.json')
    rand=read(ROOT/'stage8_evidence/evolution/random_leaderboard.json')
    baseline=read(ROOT/'stage8_evidence/evolution/baselines.json')
    best=[]
    for g in [1,2,3]:
        vals=[-r['icv_tl_mean_delta_s'] for k,r in evo.items() if k.startswith(f'L8_g{g}_')]
        cx.scatter([g-.04,g+.04],vals,color='#8E44AD',s=56,zorder=5,label='LLM candidates' if g==1 else None)
        best.append(max(vals))
        rv=[-rand[f'R8_{k}']['icv_tl_mean_delta_s'] for k in [2*g-2,2*g-1]]
        cx.scatter([g-.12,g+.12],rv,color='#16A085',marker='D',s=43,zorder=4,label='Random candidates' if g==1 else None)
    cx.plot([1,2,3],best,color=C['Ours'],marker='*',ms=13,lw=2.5,label='LLM best')
    cx.axhline(-baseline['G1_Stage8_CPDAG']['icv_tl_mean_delta_s'],color=SLATE,ls='--',lw=1.7,label='A3 default')
    cx.axhline(-rand['R8_3']['icv_tl_mean_delta_s'],color='#16A085',ls=':',lw=1.5)
    cx.text(2.97,-rand['R8_3']['icv_tl_mean_delta_s']+.0015,'R8_3',ha='right',fontsize=10.5,color='#16A085')
    cx.set_xlabel('Offline generation / random batch');cx.set_ylabel('Training ICV time-loss reduction (s)');cx.set_xticks([1,2,3]);cx.set_xlim(.65,3.35);cx.set_ylim(1.528,1.615)
    cx.legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=2,fontsize=10.5,columnspacing=.8,handlelength=1.5)
    title(cx,'(c) CT-Eureka operator search');style(cx)
    fig.text(.065,.025,'Training only.  (a) Dots and shading show eight-episode values and min–max.  (b) 32-update moving average.  (c) Scalar fitness does not establish validation superiority.',fontsize=10.5)
    save(fig,7)


def fig8():
    latency=read(E/'latency.json')['results']
    methods=['VTL-Phase','FCFS-AIM','VP-DFST','PPO','MAPPO','SAC','A5_CPDAG_NRCE_LLM6','Ours']
    C['A5_CPDAG_NRCE_LLM6']='#8E44AD'
    fig,axs=plt.subplots(1,2,figsize=(13.5,5.2))
    fig.subplots_adjust(left=.075,right=.975,top=.85,bottom=.30,wspace=.25)
    ax,bx=axs
    vals=[np.array(sum([latency[m][str(f)]['samples_ms'] for f in FLOWS],[])) for m in methods]
    # Raw recorded warm-run samples are used, including any budget exceedances.
    bp=ax.boxplot(vals,patch_artist=True,showfliers=False,widths=.58,medianprops=dict(color='white',lw=2),
                  whiskerprops=dict(color=SLATE,lw=1.1),capprops=dict(color=SLATE,lw=1.1))
    for patch,m in zip(bp['boxes'],methods):patch.set(facecolor=C[m],edgecolor=C[m],alpha=.9)
    ax.set_yscale('log');ax.set_ylim(.05,1500);ax.set_xticks(range(1,9),['VTL','FCFS','VP','PPO','MAPPO','SAC','A5','A6\nOurs'])
    ax.set_ylabel('Warm-run decision latency (ms)')
    for i,v in enumerate(vals,1):
        med=np.median(v);q=np.quantile(v,.75)
        ax.text(i+.38 if i==1 else i,med if i==1 else q*1.7,f'{med:.2f}',ha='left' if i==1 else 'center',va='bottom',fontsize=10.5,fontweight='bold',color=C[methods[i-1]])
    note(ax,'Labels: pooled median (ms)',xy=(.40,.98))
    title(ax,'(a) Per-step warm-run distribution')
    ms=['VTL-Phase','Ours','A5_CPDAG_NRCE_LLM6','PPO','MAPPO','SAC']
    for m in ms:
        yy=[latency[m][str(f)]['p99_ms'] for f in FLOWS]
        if m=='A5_CPDAG_NRCE_LLM6':bx.plot(FLOWS,yy,color=C[m],marker='D',ls='--',lw=2,label='A5 (LLM op)')
        else:curve(bx,m,FLOWS,yy)
        if m in ['VTL-Phase','Ours','A5_CPDAG_NRCE_LLM6']:
            for f,v in zip(FLOWS,yy):
                offset={'VTL-Phase':(0,9),'Ours':(0,10),'A5_CPDAG_NRCE_LLM6':(0,-17)}[m]
                if f==800 and m=='VTL-Phase':offset=(42,-25)
                bx.annotate(f'{v:.1f}',(f,v),xytext=offset,textcoords='offset points',ha='center',fontsize=10.5,color=C[m],fontweight='bold')
    bx.set_yscale('log');bx.set_ylim(4,1500);bx.set_xlim(750,1460);bx.set_xticks(FLOWS)
    bx.set_xlabel('Traffic demand (veh/h)');bx.set_ylabel('P99 decision latency (ms)')
    bx.legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,fontsize=10.5,handlelength=2,columnspacing=1)
    rl_p99=[latency[m][str(f)]['p99_ms'] for m in ['PPO','MAPPO','SAC'] for f in FLOWS]
    note(bx,f'RL P99: {min(rl_p99):.1f}–{max(rl_p99):.1f} ms',xy=(.38,.10))
    title(bx,'(b) P99 tail under demand scaling')
    for a in axs:
        a.axhspan(a.get_ylim()[0],200,color='#16A085',alpha=.07)
        a.axhline(200,color=C['Ours'],ls='--',lw=1.8)
        a.annotate('200 ms control-cycle budget',xy=(.04,200),xycoords=('axes fraction','data'),xytext=(0,6),textcoords='offset points',ha='left',fontsize=10.5,color=C['Ours'])
        a.yaxis.set_major_locator(FixedLocator([.1,1,10,100,1000] if a is ax else [10,100,1000]))
        style(a)
    exceed=[100*np.mean(v>200) for m,v in zip(methods,vals) if m=='Ours'][0]
    DERIVED['latency_pooled_medians_ms']={m:float(np.median(v)) for m,v in zip(methods,vals)}
    fig.text(.075,.025,f'Warm samples pooled across demand; boxes: IQR; whiskers: 1.5 × IQR; outlier dots omitted.  Ours: {exceed:.3f}% of recorded warm steps exceed 200 ms.',fontsize=10.5)
    save(fig,8)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',nargs='+',type=int,choices=range(1,9),default=list(range(1,9)))
    parser.add_argument('--copy',action='store_true')
    args=parser.parse_args()
    for i in args.only:globals()[f'fig{i}']()
    manifest={'master_source':str(E/'trc_master_results.json'),'inputs_sha256':INPUTS,
              'derived':DERIVED,'text_canvas_overflows':BOUNDS,'text_box_overlaps':OVERLAPS,'outputs':{}}
    for i in args.only:
        for ext in ['png','pdf']:
            p=OUT/f'{NAMES[i-1]}.{ext}'
            manifest['outputs'][str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
            if args.copy:
                DEST.mkdir(parents=True,exist_ok=True)
                shutil.copy2(p,DEST/p.name);assert sha(p)==sha(DEST/p.name)
                if ext=='png':shutil.copy2(p,BRAIN/p.name);assert sha(p)==sha(BRAIN/p.name)
    (QA/'render_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if any(BOUNDS.values()) or any(OVERLAPS.values()):raise RuntimeError('Text layout audit failed; inspect render_manifest.json')

if __name__=='__main__':main()
