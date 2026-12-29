#!/usr/bin/env python3
"""Render logged held-pool learning curves without rescoring or selecting models."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--logs',nargs='+',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained');sources={}
    for log in a.logs:
        data=log.read_bytes();rows=[]
        for line in data.decode().splitlines():
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('event')=='held':rows.append(r)
        if not rows:raise ValueError('No completed held checkpoints: '+str(log))
        x=np.array([r['step'] for r in rows]);label=log.stem
        if label.startswith('kinematic'):label='v9 coupled motion'
        elif label.startswith('cumulative'):label='v10 bounded accumulation'
        elif label.startswith('recorded_clock'):label='v11 observed clock'
        if 'batch8' in log.stem:label+=' / batch 8'
        initial=json.loads((log.with_suffix('')/'initial_held.json').read_text())
        axes[0,0].plot(x,[r['score'] for r in rows],label=label)
        axes[0,1].plot(x,[r['metrics']['motion_effect']/r['metrics']['zero_motion'] for r in rows])
        axes[1,0].plot(x,[r['metrics']['physical']/initial['physical'] for r in rows])
        axes[1,1].plot(x,[r['metrics']['control']/initial['control'] for r in rows])
        sources[str(log)]=dict(sha256=hashlib.sha256(data).hexdigest(),last_completed_step=int(x[-1]))
    for ax,title in zip(axes.flat,['Worst domain/objective relative to its own parent','Motion effect error / zero-effect error','All-feature physical error / parent','Control cross-entropy / parent']):
        ax.axhline(1,color='#555',ls='--',lw=1);ax.set_title(title,fontsize=10);ax.set_xlabel('Optimizer steps');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Held intervention diagnostics — complete objectives retained',fontsize=13)
    fig.savefig(a.output,dpi=170);plt.close(fig)
    a.output.with_suffix('.json').write_text(json.dumps(dict(sources=sources,scope='Learning diagnostics only, not qualification; partial logs end at last completed held audit',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')


if __name__=='__main__':main()
