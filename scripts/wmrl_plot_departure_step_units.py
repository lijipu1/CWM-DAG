#!/usr/bin/env python3
"""Compare physical-step departure supervision with the completed common-position-balanced control."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_training(folder,last):
    content=(folder/'training.log').read_bytes()
    # Preserve the exact snapshot, but a concurrently appended incomplete JSON
    # line cannot count as a completed evaluation.
    lines=content[:content.rfind(b'\n')+1].decode().splitlines()
    rows=[json.loads(s) for s in lines if s.startswith('{')]
    rows=[r for r in rows if r.get('event')=='held' and r['step']<=last]
    if [r['step'] for r in rows]!=list(range(100,last+1,100)):
        raise ValueError('Every scheduled evaluation through the requested step is required')
    initial=json.loads((folder/'training/initial_held.json').read_text())
    return content,rows,initial


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('reference','candidate','output'):ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--last-step',type=int,required=True)
    a=ap.parse_args()
    if a.last_step not in range(100,4001,100):raise ValueError('Scheduled step between100 and4000 required')
    outputs=[a.output,a.output.with_suffix('.json'),a.output.with_suffix('.reference.jsonl'),a.output.with_suffix('.candidate.jsonl')]
    if any(p.exists() for p in outputs):raise FileExistsError('Preserve previous figures and snapshots')
    load=lambda p:json.loads(p.read_text())
    left=load(a.reference/'training/protocol.json');right=load(a.candidate/'training/protocol.json')
    differences={k for k in left.keys()|right.keys() if left.get(k)!=right.get(k)}
    expected={'code_sha256','confirmed_departure_scope','confirmed_departure_targets','confirmed_departure_weight'}
    if differences!=expected:raise ValueError('Not the frozen confirmed-departure supervision comparison')
    old=read_training(a.reference,a.last_step);new=read_training(a.candidate,a.last_step)
    for key in ('zero_control','zero_effect','zero_motion','zero_inside_path_effect'):
        if any(row['metrics'][key]!=old[2][key] for group in (old,new) for row in group[1]) or new[2][key]!=old[2][key]:
            raise ValueError('Different held target populations')
    fig,axes=plt.subplots(6,2,figsize=(11,19),layout='constrained')
    metrics=[('Worst domain/objective / own initial model',None),('Inside path-position loss','inside_path_position'),
        ('Absolute distance/speed loss','absolute_motion'),('Full physical-state loss','physical'),
        ('Control cross-entropy','control'),('Motion-effect error / zero-effect error','motion_effect'),
        ('Inside paired-position difference loss','inside_path_effect'),
        ('Inside paired-position common loss','inside_path_common'),
        ('Survival loss','survival'),('Phase-proposal excess','phase_proposal_excess'),
        ('Confirmed departure reachability / physical step squared','departure_reachability')]
    xs=np.arange(0,a.last_step+1,100)
    for label,color,group in [('Complete common-position-balanced control','#81705b',old),('Physical-step departure supervision','#176d91',new)]:
        _,rows,initial=group;values=[initial]+[r['metrics'] for r in rows]
        for ax,(title,key) in zip(axes.flat,metrics):
            if key=='departure_reachability' and key not in initial:continue
            y=([1.]+[r['score'] for r in rows]) if key is None else [v[key]/v['zero_motion'] if key=='motion_effect' else v[key] for v in values]
            ax.plot(xs,y,label=label,color=color,linewidth=1.5)
            if key is None:ax.scatter([rows[-1]['selected_step']],[min(y)],color=color,s=35,zorder=5)
            ax.set(title=title,xlabel='Additional optimizer steps');ax.grid(alpha=.18)
    axes[0,0].axhline(1,color='#777',linestyle='--',linewidth=1);axes[2,1].axhline(1,color='#777',linestyle='--',linewidth=1)
    axes[0,0].legend(fontsize=9)
    axes[-1,-1].set_visible(False)
    fig.suptitle(f'Physical-step departure supervision: {a.last_step}/4000 steps\nHeld training-seed diagnostics; no world-model qualification or traffic benefit',fontsize=12)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=150);plt.close(fig)
    outputs[2].write_bytes(old[0]);outputs[3].write_bytes(new[0])
    files=[Path(__file__).resolve(),a.reference/'training/protocol.json',a.candidate/'training/protocol.json',
           a.reference/'training/initial_held.json',a.candidate/'training/initial_held.json',*outputs[2:]]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=dict(scope=__doc__,last_step=a.last_step,protocol_changed_fields=sorted(differences),
        reference_selected=old[1][-1]['selected_step'],candidate_selected=new[1][-1]['selected_step'],isolated_single_factor=True,
        snapshot_scope='complete bytes read at export; only complete evaluations through last_step plotted',
        source_sha256={str(p.resolve()):sha(p) for p in files},plot_sha256=sha(a.output),
        final_metrics={'reference':old[1][-1],'candidate':new[1][-1]},joint_qualified=False,actor_trained=False)
    outputs[1].write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(a.output.resolve()),last_step=a.last_step,
        reference_selected=report['reference_selected'],candidate_selected=report['candidate_selected'])))


if __name__=='__main__':main()
