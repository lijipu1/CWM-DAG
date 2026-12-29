#!/usr/bin/env python3
"""Finish evidence after the frozen full4000-step, six-model control completes.

Never train or select a model here. Verify the independently recorded geometry
and controller bytes, summarize every audit, and plot the complete paired run.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('state','static-inputs','output','summary','figure'):
        ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if any(p.exists() for p in (a.output,a.summary,a.figure,a.figure.with_suffix('.json'))):
        raise FileExistsError('Preserve all existing result artifacts')
    load=lambda p:json.loads(Path(p).read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    static=load(a.static_inputs)
    if static['status']!='pretraining_verified':raise ValueError('Original independent static-input snapshot required')
    files=[Path(__file__).resolve(),a.static_inputs,*[ROOT/'scripts'/n for n in (
        'wmrl_atomic_json.py','wmrl_summarize_continuation_control.py','wmrl_compare_audit_members.py',
        'wmrl_compare_response_audits.py','wmrl_compare_reward_members.py','wmrl_plot_continuation_comparison.py')]]
    hashes={str(p):sha(p) for p in files}
    a.output.mkdir();save=lambda n,v:write(a.output/n,v)
    state=dict(status='waiting',scope=__doc__,source_sha256=hashes,experiment_state=str(a.state),
        started_at=time.time(),joint_qualified=False,actor_trained=False,formal_acceptance_evaluated=False)
    save('state.json',state)
    try:
        deadline=time.monotonic()+4*3600
        while True:
            experiment=load(a.state)
            if experiment['status'] in ('failed','aborted'):raise RuntimeError('Frozen experiment did not complete: '+str(experiment.get('error')))
            if experiment['status']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Full training and independent audits remain incomplete')
            time.sleep(5)
        if len(experiment['completed_audits'])!=4 or len(experiment['model_roles'])!=6 or not experiment['equal_total_budget_graph_ablation']:
            raise ValueError('Complete four-audit, six-model equal-budget contract required')
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Finalization source changed')
        if any(sha(p)!=h for p,h in static['source_sha256'].items()):raise ValueError('A recorded geometry/controller input changed')
        save('static_inputs_postrun.json',dict(status='complete',snapshot_sha256=sha(a.static_inputs),
            source_sha256=static['source_sha256'],all_bytes_equal_pretraining=True,verified_at=time.time(),
            scope='Independent before/after static input proof; not a retroactive addition to original driver hashes'))
        state['status']='summarizing';save('state.json',state)
        subprocess.run([sys.executable,str(ROOT/'scripts/wmrl_summarize_continuation_control.py'),
            '--state',str(a.state),'--output',str(a.summary)],check=True,cwd=ROOT)
        subprocess.run([sys.executable,str(ROOT/'scripts/wmrl_plot_continuation_comparison.py'),
            '--reference',str(Path(experiment['reference_state']).parent),'--candidate',str(a.state.parent),
            '--last-step','4000','--output',str(a.figure)],check=True,cwd=ROOT)
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Finalization source changed')
        summary=load(a.summary)
        state.update(status='complete',finished_at=time.time(),selected_step=summary['selection']['step'],
            diagnostic_screen_pass={k:v['diagnostic_screen_pass'] for k,v in summary['models'].items()},
            summary=str(a.summary),summary_sha256=sha(a.summary),figure=str(a.figure),figure_sha256=sha(a.figure),
            complete_experiment_state_sha256=sha(a.state))
        save('state.json',state);print(json.dumps(state),flush=True)
    except BaseException as error:
        state.update(status='failed',error=repr(error),finished_at=time.time());save('state.json',state);raise


if __name__=='__main__':main()
