#!/usr/bin/env python3
"""Finish the predeclared new-clock verification and full dynamics experiment.

Each subprocess must succeed before the next starts. No failed cases are dropped,
no candidate is promoted, and no Actor is trained by this pipeline.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/causal_reward_20261115'
DATA=Path('/home/abc/traffic_research')
CPU=Path('/home/abc/.venvs/v348/bin/python')
GPU=Path('/home/abc/.venvs/v348-wmrl-cuda/bin/python')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--completion-pid',type=int,required=True)
    a=ap.parse_args()
    state_path=BASE/'multiclock_pipeline_state.json'
    if state_path.exists():raise FileExistsError(state_path)
    state=dict(status='waiting_for_full_completion',stages=[],actor_trained=False,default_policy_replaced=False)
    save=lambda:state_path.write_text(json.dumps(state,indent=2)+'\n')
    save()
    proposal=BASE/'multiclock_full_proposal.json'
    complete=DATA/'wmrl_fork/multiclock_full_completion_20261115'
    responses=DATA/'wmrl_fork/sustained_train_multiclock_20261115'
    audited=DATA/'wmrl_fork/multiclock_full_audited_20261115'
    repaired=DATA/'wmrl_fork/multiclock_full_repaired_20261115'
    checked=DATA/'wmrl_fork/multiclock_repaired_audited_20261115'
    verified=DATA/'wmrl_fork/multiclock_responses_verified_20261115'
    replay=DATA/'wmrl_data/multiclock_full_intervention_replay_20261115'
    windows=DATA/'wmrl_data/multiclock_intervention_windows_20261115'
    def run(name,script,args,gpu=False):
        cmd=[str(GPU if gpu else CPU),str(ROOT/'scripts'/script),*map(str,args)]
        entry=dict(name=name,command=cmd,source_sha256=hashlib.sha256((ROOT/'scripts'/script).read_bytes()).hexdigest(),status='running')
        state['stages'].append(entry);state.update(status='running',active_stage=name);save()
        print(json.dumps(dict(stage=name,event='started')),flush=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        if gpu:env.update(CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false')
        with (BASE/(name+'.log')).open('x') as log:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        entry.update(status='complete' if result.returncode==0 else 'failed',returncode=result.returncode);save()
        if result.returncode:raise RuntimeError(f'{name} failed; retained log and output')
        print(json.dumps(dict(stage=name,event='complete')),flush=True)
    try:
        while True:
            try:os.kill(a.completion_pid,0)
            except ProcessLookupError:break
            time.sleep(5)
        summary=json.loads((complete/'completion_summary.json').read_text())
        cards=json.loads(proposal.read_text())['training_cards']
        if len(summary)!=1328 or {r['case_id'] for r in summary}!={r['case_id'] for r in cards}:
            raise ValueError('Predeclared1328 intervention population changed')
        run('multiclock_full_array_audit','wmrl_validate_completion_trajectories.py',
            ['--completion',complete,'--proposal',proposal,'--output',audited])
        results=json.loads((audited/'completion_summary.json').read_text())
        if not all(r['accepted'] for r in results):
            run('multiclock_origin_repair','wmrl_repair_fork_from_origin.py',
                ['--completion',audited,'--proposal',proposal,'--output',repaired,'--workers',8])
            run('multiclock_repaired_array_audit','wmrl_validate_completion_trajectories.py',
                ['--completion',repaired,'--proposal',proposal,'--output',checked])
        else:checked=audited
        if not all(r['accepted'] for r in json.loads((checked/'completion_summary.json').read_text())):
            raise ValueError('Independent repair still fails complete trajectory verification')
        run('multiclock_merge','wmrl_merge_verified_responses.py',
            ['--responses',responses,'--completion',checked,'--output',verified])
        run('multiclock_build_replay','wmrl_build_intervention_replay.py',
            ['--completion',checked,'--proposal',proposal,'--output',replay])
        run('multiclock_prepare_windows','wmrl_prepare_intervention_windows.py',
            ['--replays',replay,'--expected-cases',1328,'--output',windows])
        run('multiclock_motion_h20','wmrl_adapt_action_dynamics.py',[
            '--old-data',DATA/'wmrl_data/full_population_v4_20261115',
            '--new-data',DATA/'causal_actor2000_train_replay_20261115',
            '--responses',DATA/'wmrl_fork/action_responses_verified_20261115',DATA/'wmrl_fork/sustained_responses_verified_20261115',
            '--additional-training-responses',verified,
            '--parent',BASE/'sustained_joint_h20_balanced/selected_model.pkl',
            '--intervention-windows',DATA/'wmrl_data/verified_intervention_windows_20261115',
            '--additional-intervention-windows',windows,'--output',BASE/'multiclock_motion_h20',
            '--steps',4000,'--batch',2,'--pair-batch',2,'--horizon',20,'--motion-recovery','--motion-effect',
            '--response-mean-weight',.5,'--audit-draws',4,'--exact-rollout-gradients',
            '--balance-response-gradients','--stratify-motion-responses','--retain-checkpoints'],gpu=True)
        state.update(status='complete',joint_qualified=False,formal_acceptance_evaluated=False);save()
    except Exception as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
