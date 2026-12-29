"""Record hashes of executable inputs and environment without changing them."""
from pathlib import Path
import sys,json,math,platform,subprocess,importlib.metadata as md
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.runtime_tmp/stage9_deps'))
from scripts.stage9_benchmark import sha,write,EVIDENCE,TRAIN_RL,CASES

def main():
    training={}
    for method in ('PPO','MAPPO','SAC'):
        rows=[json.loads(p.read_text()) for p in sorted((EVIDENCE/'rl_training'/method).glob('episode_*.json'))]
        assert len(rows)==24 and [r['episode'] for r in rows]==list(range(1,25))
        for row in rows:
            assert row['device']=='cuda:0' and row['cuda_visible_devices']=='2'
            for key in ('reward','actor_loss','critic_loss','entropy','actor_l2','critic_l2'):
                assert math.isfinite(row[key]),(method,row['episode'],key)
            assert all(math.isfinite(v) for values in row['gradient_metrics'] for v in values)
        assert rows[-1]['actor_l2']!=rows[0]['actor_l2'] and rows[-1]['critic_l2']!=rows[0]['critic_l2']
        if method=='SAC':assert rows[-1]['updates']==1536 and all(r['episode_updates']==64 for r in rows)
        training[method]={'episodes':24,'all_logged_metrics_finite':True,'physical_gpu':2,'decision_steps':sum(r['decision_steps'] for r in rows),'updates':rows[-1]['updates'],'actor_and_critic_norms_changed':True}
    write(EVIDENCE/'training_audit.json',training)
    files=list((ROOT/'scripts').glob('stage9*.py'))+[ROOT/'src/baselines/trc_sota_controllers.py',ROOT/'src/baselines/rl_marl_baselines.py',ROOT/'tests/test_stage9_trc_baselines.py']
    files+=list((EVIDENCE/'rl_training').glob('*/checkpoint.pkl'))
    freeze=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())
    cp=Path(freeze['checkpoint']['path']);files.append(cp)
    packages={}
    for name in ['jax','jaxlib','flax','optax','numpy','scipy','matplotlib','libsumo','eclipse-sumo','sumo-data','orbax-checkpoint','tensorstore']:
        try:packages[name]=md.version(name)
        except md.PackageNotFoundError:packages[name]='not a distribution name'
    gpu=subprocess.run(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout
    write(EVIDENCE/'environment_and_inputs.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),packages=packages,gpu_inventory=gpu,physical_gpu=2,cuda_visible_devices='2',xla_python_client_preallocate='false',train_cases=TRAIN_RL,validation_cases=CASES,blind_seeds_evaluated=[],sha256={str(p.relative_to(ROOT)):sha(p) for p in files},dependency_isolation='.runtime_tmp/stage9_deps; base venv unchanged',frozen_stage8_input_manifest_sha256=sha(ROOT/'stage8_evidence/frozen_before_eval.json')))
if __name__=='__main__':main()
