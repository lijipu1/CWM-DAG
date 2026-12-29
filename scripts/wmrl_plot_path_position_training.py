#!/usr/bin/env python3
"""Plot immutable snapshots of full position-supervision training diagnostics."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--training',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();log=a.training.parent/'training.log';content=log.read_bytes()
    if a.output.exists():raise FileExistsError(a.output)
    rows=[json.loads(line) for line in content.decode().splitlines() if line.startswith('{')]
    rows=[r for r in rows if r.get('event')=='held']
    if not rows:raise ValueError('No completed held evaluation')
    initial=json.loads((a.training/'initial_held.json').read_text())
    xs=np.r_[0,[r['step'] for r in rows]];values=[initial]+[r['metrics'] for r in rows]
    series=[('Worst domain/objective relative to parent',[1.]+[r['score'] for r in rows])]
    for title,key in [('Inside path-position loss / parent','inside_path_position'),
                      ('Absolute distance/speed loss / parent','absolute_motion'),
                      ('Full physical-state loss / parent','physical'),('Control cross-entropy / parent','control')]:
        series.append((title,[r[key]/initial[key] for r in values]))
    series.append(('Motion-effect error / zero-effect error',[r['motion_effect']/r['zero_motion'] for r in values]))
    fig,axes=plt.subplots(3,2,figsize=(11,10),layout='constrained');selected=rows[-1]['selected_step']
    for ax,(title,y) in zip(axes.flat,series):
        ax.plot(xs,y,color='#176d91',linewidth=1.5);ax.axhline(1,color='#777',linestyle='--',linewidth=1)
        ax.axvline(selected,color='#ac6200',linestyle=':',linewidth=1)
        ax.set(title=title,xlabel='Additional optimizer steps');ax.grid(alpha=.18)
    fig.suptitle(f"Complete model continuation: {xs[-1]}/4000 steps | selected {selected}\nTraining diagnostics only; no Actor or traffic benefit certified",fontsize=12)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=150);plt.close(fig)
    snapshot=a.output.with_suffix('.jsonl');snapshot.write_bytes(content)
    report=dict(scope=__doc__,last_completed_step=int(xs[-1]),selected_step=selected,
        log_snapshot=str(snapshot.resolve()),snapshot_sha256=hashlib.sha256(content).hexdigest(),
        initial_sha256=hashlib.sha256((a.training/'initial_held.json').read_bytes()).hexdigest(),
        plot_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        formal_acceptance_evaluated=False)
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
