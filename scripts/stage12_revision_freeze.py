"""Freeze a disclosed second evaluation after execution-authority validation."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory
REV=EVIDENCE/'revisions/guard_authority_v2'


def main():
    protect_worker();wait_for_memory()
    target=EVIDENCE/'frozen_before_eval.json';assert not target.exists() and not (OUT/'scan').exists()
    previous=json.loads((REV/'frozen_before_eval.json').read_text())
    training=json.loads((EVIDENCE/'training_frozen_inputs.json').read_text())
    assert all(sha(ROOT/n)==h for n,h in training['files'].items())
    current=sha(ROOT/'src/control/conflict_gap_controller.py')
    assert current==training['controller_sha256']
    development=json.loads((EVIDENCE/'guard_authority_development_gate.json').read_text());assert development['passed']
    for method,rows in development['runs'].items():
        assert len(rows)==12 and all(r['controller_sha256']==current for r in rows)
    for name in ('pilot_a1_final_gate.json','pilot_a2_final_gate.json'):
        assert json.loads((EVIDENCE/name).read_text())['passed']
    regressions=[]
    for q in (2200,2400):
        path=OUT/'guard_authority_regression_v2'/f'f{q}_p0.2_s73/CWM-DAG/complete.json'
        row=json.loads(path.read_text())
        assert row['controller_sha256']==current and row['completed']==row['generated_population']
        assert row['icv_collisions']==0 and row['hdv_control_commands']==0
        regressions.append(path)
    algorithms={}
    for method in ('PPO','MAPPO','SAC'):
        folder=EVIDENCE/'rl_training'/method;record=json.loads((folder/'complete.json').read_text())
        assert record['episodes']==24 and record['controller_sha256']==current
        assert record['checkpoint_sha256']==sha(folder/'checkpoint.pkl')
        rows=[json.loads(p.read_text()) for p in (OUT/'m2_training').glob(f'*/{method}/complete.json')]
        assert len(rows)==24 and {r['controller_sha256'] for r in rows}=={current}
        algorithms[method]=dict(episodes=24,all_completed=all(r['completed']==r['generated_population'] for r in rows),
            icv_collisions=sum(r['icv_collisions'] for r in rows),total_collisions=sum(r['total_collisions'] for r in rows),
            hdv_commands=sum(r['hdv_control_commands'] for r in rows),controller_sha256=[current],checkpoint_sha256=record['checkpoint_sha256'])
    write(EVIDENCE/'rl_training_integrity.json',dict(algorithms=algorithms,all_24_episodes=True,controller_identical=True,revision='guard_authority_v2'))
    paths=set(previous['files'])|set(training['files'])
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'src').rglob('*.py'))
    paths.update('scripts/'+name for name in ('stage12_revision_freeze.py','stage12_revision_development.py','stage12_revision_pipeline.py'))
    paths.update('stage12_evidence/'+name for name in ('guard_authority_development_gate.json','guard_authority_development_registration.json',
        'guard_authority_revision.json','rl_training_integrity.json','vehicle_coverage_audit_protocol.json'))
    paths.update(str(p.relative_to(ROOT)) for p in regressions)
    paths.add('scripts/stage12_revision_regression.py')
    for method in algorithms:
        paths.update(f'stage12_evidence/rl_training/{method}/{name}' for name in ('checkpoint.pkl','complete.json'))
    files={name:sha(ROOT/name) for name in sorted(paths)}
    write(target,dict(time=time.time(),controller_sha256=current,files=files,routes=previous['routes'],
        evaluation_seeds=[42,73],calibration_seeds=list(range(2201,2213)),audit_seeds=list(range(3101,3113)),
        operator_gain_verified=True,physics_pilots_preceded_freeze=True,revision='guard_authority_v2',
        superseded_freeze_path=str((REV/'frozen_before_eval.json').relative_to(ROOT)),superseded_freeze_sha256=sha(REV/'frozen_before_eval.json'),
        disclosure='The first frozen official grid exposed false current-entry authority during physical stopping. Its complete records are retained. The correction preserves physical caps and original supervisor thresholds, restores native right of way during a guarded stop, and was checked on affected 42/73 cases. All policies were retrained and fixed learned settings revalidated on disjoint development cases. This second grid is a disclosed regression evaluation, not an untouched holdout.'))


if __name__=='__main__':main()
