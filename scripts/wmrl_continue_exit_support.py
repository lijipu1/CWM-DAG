#!/usr/bin/env python3
"""Evaluate one physical-support change at the predeclared v13 final4000 weights.

Keep all learned arrays, architecture, cases, objectives, arrivals and random
draws. Compare original/supported models with the same new inference tree on
both complete176-case populations and both1024-window reward domains. Eight
draws remain diagnostic; no Actor or blind test is launched by this driver.
"""
from pathlib import Path
import argparse,json,os,pickle,subprocess,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha
from src.wmrl import exit_support as ES,path_progress as PP,arrivals as A


def verify_observed_support(proof,support):
    rows=[]
    for teacher,verified in zip(proof['teachers'],support['teachers']):
        pair=Path(teacher['pair']);runtime=pair/'controlled/runtime'
        replay=runtime/'rl_transitions.npz';contract=runtime/'rl_contract.json'
        for p in (replay,contract):
            if sha(p)!=teacher['input_sha256'][str(p)]:raise ValueError('Measured trajectory changed')
        ES.validate_config(json.loads((runtime/'conflict_gap_audit.json').read_text())['config'])
        lookup=A.canonical_lane_lookup(json.loads(contract.read_text())['lane_ids'])
        with np.load(replay) as z:
            raw=z['tokens'].astype(np.float32);mask=z['mask'];vid=z['vid']
            lane=np.where(z['lane']>=0,lookup[np.maximum(z['lane'],0)],-1)
        progress=PP.trajectory(raw,mask,vid,.4)
        possible=ES.possible(raw[:-1],mask[:-1],lane[:-1],progress[:-1],np)
        continues=((vid[:-1,:,None]==vid[1:,None,:])&mask[1:,None,:]).any(-1)
        departure=mask[:-1]&~continues
        rejected=int((departure&~possible).sum())
        if rejected or int(departure.sum())!=verified['departures']:
            raise ValueError('Production support excludes a real departure or changes population')
        rows.append(dict(pair=str(pair),contexts=int(mask[:-1].sum()),departures=int(departure.sum()),
            true_departures_rejected=rejected,impossible_contexts=int((mask[:-1]&~possible).sum())))
    return dict(status='complete',teachers=rows,contexts=sum(r['contexts'] for r in rows),
        departures=sum(r['departures'] for r in rows),true_departures_rejected=0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('prior-state','position-proof','support-proof','hazard-proof','environment','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args();load=lambda p:json.loads(Path(p).read_text())
    if a.output.exists():raise FileExistsError(a.output)
    prior=load(a.prior_state);planned=load(a.prior_state.parent/'planned_training_protocol.json')
    baseline=Path(prior['predeclared_models'][0])
    if baseline.name!='final_model.pkl' or planned['steps']!=4000:raise ValueError('Fixed complete4000-step endpoint required')
    proofs=[load(p) for p in (a.position_proof,a.support_proof,a.hazard_proof)]
    if any(p['status']!='complete' for p in proofs):raise ValueError('Complete observation diagnostics required')
    if [r['pair'] for r in proofs[0]['teachers']]!=[r['pair'] for r in proofs[1]['teachers']] or len(proofs[0]['teachers'])!=72:
        raise ValueError('Different complete observed populations')
    if proofs[2]['totals']['impossible_false_departures']<=0 or proofs[2]['totals']['impossible_true_departures']!=0:
        raise ValueError('No verified erroneous unsupported events to repair')
    arrival=Path(prior['arrival']);a.output.mkdir(parents=True);queue=a.output/'queue_state.json'
    files=[Path(__file__),a.position_proof,a.support_proof,a.hazard_proof,a.environment,arrival,
        ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_reward_training_fit.py',
        ROOT/'scripts/wmrl_upgrade_exit_support.py',ROOT/'scripts/wmrl_audit_action_responses.py',
        ROOT/'scripts/wmrl_audit_rewards.py',ROOT/'src/control/conflict_gap_controller.py',
        ROOT/'data/metadata/movement_map.json',ROOT/'data/metadata/junction_82_conflict_zones.json',
        ROOT/'data/sumo/chongqing_full.net.xml',
        *sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in files}
    state=dict(status='waiting_for_complete_v13',scope=__doc__,source_sha256=hashes,
        predecessor=str(a.prior_state.resolve()),baseline=str(baseline),arrival=str(arrival),
        draws=8,reward_batches_per_domain=1024,completed_audits=[],train_steps=0,
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:write(queue,state);save()
    def frozen():
        if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Frozen support experiment input changed')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('JAX_PLATFORMS',None)
    def run(command,log):
        frozen()
        with log.open('x') as stream:subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        frozen()
    try:
        observed=verify_observed_support(*proofs[:2]);write(a.output/'production_observed_support.json',observed)
        if observed['contexts']!=888776 or observed['departures']!=15762:raise ValueError('Incomplete observed check')
        deadline=time.monotonic()+10*3600
        while True:
            previous=load(a.prior_state)
            if previous['status']=='failed':raise RuntimeError('Preceding full experiment failed operationally')
            if previous['status']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Predecessor incomplete')
            time.sleep(5)
        if len(previous['completed_audits'])!=4:raise ValueError('Predecessor full audits incomplete')
        frozen();hashes[str(baseline.resolve())]=sha(baseline)
        if hashes[str(baseline.resolve())]!=previous['models_sha256'][str(baseline)]:raise ValueError('Fixed endpoint changed')
        packages=json.loads(subprocess.check_output([sys.executable,'-c',
            'import json,importlib.metadata as m;print(json.dumps(sorted([[d.metadata["Name"],d.version] for d in m.distributions()])))'],text=True,env=env))
        if packages!=load(a.environment)['packages']:raise ValueError('GPU environment changed')
        gpu=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        if gpu!='GPU-33a272d8-8284-b6c9-5284-40b328b5674e':raise ValueError('GPU identity changed')
        run([sys.executable,str(ROOT/'scripts/wmrl_upgrade_exit_support.py'),'--parent',str(baseline),
            '--output',str(a.output/'supported_model')],a.output/'migration.log')
        candidate=a.output/'supported_model/world_model.pkl';models=[baseline,candidate]
        before=pickle.loads(baseline.read_bytes())['params'];after=pickle.loads(candidate.read_bytes())['params']
        if any(after[n].tobytes()!=v.tobytes() for n,v in before.items()):raise ValueError('Learned network changed')
        hashes[str(candidate.resolve())]=sha(candidate)
        state.update(status='running',stage='independent_audits',models_sha256={str(p):sha(p) for p in models},
            original_parameters_byte_equal=True,started_at=time.time(),gpu=gpu);save()
        for label,source in zip(('short','sustained'),planned['sources']['responses']):
            out=a.output/(label+'_dev8')
            run([sys.executable,str(ROOT/'scripts/wmrl_audit_action_responses.py'),'--responses',source,
                 '--models',*map(str,models),'--arrival',str(arrival),'--output',str(out),'--draws','8','--decompose-population'],
                a.output/(label+'_dev8.log'))
            state['completed_audits'].append(str(out));save()
        for label in ('old','new'):
            contract=load(a.prior_state.parent/(label+'_reward1024/protocol.json'))
            out=a.output/(label+'_reward1024')
            run([sys.executable,str(ROOT/'scripts/wmrl_audit_rewards.py'),'--data',*contract['data_sources'],
                 '--models',*map(str,models),'--output',str(out),'--batches','1024','--sampling-seed','29021'],
                a.output/(label+'_reward1024.log'))
            state['completed_audits'].append(str(out));save()
        state.update(status='complete',stage='complete',finished_at=time.time());save()
    except BaseException as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
