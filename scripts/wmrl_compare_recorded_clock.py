#!/usr/bin/env python3
"""Equal-budget complete-model recorded-clock-coupling experiment after frozen v10 control."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_verify_optimizer_control import compare_numeric


def verify_protocols(old,new):
    changed={k for k in old.keys()|new.keys() if old.get(k)!=new.get(k)}
    if changed!={'parent_sha256','code_sha256'}:
        raise ValueError('Uncontrolled recorded-clock comparison differences: '+str(sorted(changed)))
    return sorted(changed)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--control-state',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--preflight',type=Path,required=True,help='Completed legacy physical forecast byte-parity report')
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    state_path=a.output.with_name(a.output.name+'_comparison_state.json');log_path=a.output.with_suffix('.log')
    if any(p.exists() for p in (a.output,state_path,log_path)):raise FileExistsError(a.output)
    control=json.loads(a.control_state.read_text());command=list(control['command'])
    baseline=Path(command[command.index('--output')+1])
    if not baseline.is_absolute():baseline=a.control_state.parent.parent.parent/baseline
    command[1]=str(ROOT/'scripts/wmrl_adapt_action_dynamics.py')
    command[command.index('--parent')+1]=str(a.parent.resolve())
    command[command.index('--output')+1]=str(a.output.resolve())
    protocol=json.loads((baseline/'protocol.json').read_text())
    migration=json.loads((a.parent.parent/'migration.json').read_text())
    if migration['parent_sha256']!=protocol['parent_sha256'] or not migration['original_parameters_byte_equal']:
        raise ValueError('The recorded-clock migration has a different original parent')
    if hashlib.sha256(a.parent.read_bytes()).hexdigest()!=migration['checkpoint_sha256']:
        raise ValueError('Migrated parent checkpoint changed')
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),ROOT/'scripts/wmrl_adapt_action_dynamics.py',ROOT/'scripts/wmrl_verify_optimizer_control.py',
                  ROOT/'scripts/wmrl_compare_response_optimizer.py',ROOT/'src/control/conflict_gap_controller.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]}
    state=dict(status='waiting_for_control',baseline=str(baseline.resolve()),command=command,
        source_sha256=source_hashes,parent_sha256=migration['checkpoint_sha256'],
        actor_trained=False,joint_qualified=False,formal_acceptance_evaluated=False)
    save=lambda:state_path.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n')
    save()
    try:
        deadline=time.monotonic()+7200
        while True:
            control=json.loads(a.control_state.read_text())
            if control['status']=='failed':raise RuntimeError('Original optimizer control failed')
            if control['status']=='complete':break
            if time.monotonic()>deadline:raise TimeoutError('Original control did not finish within two hours')
            time.sleep(5)
        state['status']='waiting_for_legacy_parity';save()
        while not a.preflight.exists():
            if time.monotonic()>deadline:raise TimeoutError('Legacy physical forecast parity did not finish')
            time.sleep(5)
        parity=json.loads(a.preflight.read_text())
        if not parity['all_arrays_byte_equal'] or not any(r['sha256']==migration['parent_sha256'] for r in parity['models']):
            raise ValueError('The preceding complete physical-lane parent was not byte-verified')
        for name,digest in parity['source_sha256']['candidate'].items():
            if source_hashes.get(name)!=digest:raise ValueError('Parity source differs from training: '+name)
        state['legacy_parity_sha256']=hashlib.sha256(a.preflight.read_bytes()).hexdigest()
        for name,digest in source_hashes.items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Source changed: '+name)
        state.update(status='running',started_at=time.time());save()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        with log_path.open('x') as log:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Recorded-clock experiment failed: '+str(result.returncode))
        other=json.loads((a.output/'protocol.json').read_text());changes=verify_protocols(protocol,other)
        before=json.loads((baseline/'initial_held_domains.json').read_text())
        after=json.loads((a.output/'initial_held_domains.json').read_text())
        zero_report=lambda values:{domain:{k:row[k] for k in ('zero_control','zero_effect','zero_motion')} for domain,row in values.items()}
        target_check=compare_numeric(zero_report(before),zero_report(after))
        for name,digest in source_hashes.items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Source changed: '+name)
        state.update(status='complete',finished_at=time.time(),controlled_differences=changes,
            unchanged_target_baselines=True,target_numeric_verification=target_check,
            baseline_report=json.loads((baseline/'response_report.json').read_text()),
            candidate_report=json.loads((a.output/'response_report.json').read_text()))
        save()
    except Exception as error:
        state.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
