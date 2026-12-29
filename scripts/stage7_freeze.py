"""Fail-closed freeze, performed only after training qualification and tests."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage7_tail_diagnosis import sha,write
from scripts.stage7_gpu_finetune import OUT as GPU,EXPERIMENT,PARENT,selected_inputs
from scripts.stage7_frozen_eval import ARMS,FROZEN,DEV,MATRIX

def main():
    assert json.loads((GPU/'flagship_training_qualification.json').read_text())['qualified_for_frozen_dev'], 'Training gates failed'
    tests=json.loads((ROOT/'stage7_evidence/test_summary.json').read_text())
    assert tests['full_suite_passed'] is True and tests['stage7_regressions_passed'] is True, 'Tests not passed'
    before=json.loads((ROOT/'stage7_evidence/before.json').read_text())
    for kind in ('assets','gates','evidence'):
        assert all(sha(ROOT/p)==h for p,h in before[kind].items()), f'Protected {kind} changed'
    selection=json.loads((EXPERIMENT/'selection.json').read_text())
    operator,config=selected_inputs();random=Path(selection['operators'][selection['random']]['path'])
    checkpoint=json.loads((GPU/'checkpoint_selection.json').read_text())
    assert sha(checkpoint['path'])==checkpoint['sha256']
    env=ROOT/'stage7_evidence/environment.json'
    write(env,dict(python=sys.executable,pip_freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),
        nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True),time=time.time()))
    files=set(ROOT.glob('src/**/*.py'))|set(ROOT.glob('scripts/**/*.py'))|set(ROOT.glob('tests/**/*.py'))
    files|=set(ROOT.glob('configs/**/*.yaml'))|set(ROOT.glob('*.py'))|{ROOT/p for p in before['assets']}
    files|={Path(checkpoint['path']),PARENT,operator,random,config,env}
    files|={Path(v['path']) for v in selection['operators'].values()}
    base=EXPERIMENT/'train/f800_p0.6_s1001'
    g0=json.loads((base/ARMS[0]/'gap_config.json').read_text())
    g1=json.loads((base/ARMS[2]/'gap_config.json').read_text())
    profiles={}
    for arm in ARMS:
        profile=copy.deepcopy(g0 if arm in ARMS[:2] else g1)
        profile['courtesy_enabled']=arm==ARMS[1]
        profile['dynamic_row_operator_path']=None if arm in ARMS[:3] else str(random if arm==ARMS[3] else operator)
        profile['wm_counterfactual_scorer_enabled']=arm in ARMS[5:]
        profile.pop('reciprocal_explore_seed')
        profiles[arm]=profile
    payload=dict(frozen_at=time.time(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files={str(p.resolve()):sha(p) for p in sorted(files)},gap_config=json.loads(config.read_text()),effective_gap_configs=profiles,
        per_episode_config_rule='reciprocal_explore_seed is the registered episode seed; explore probability remains zero',
        llm_operator=dict(path=str(operator),sha256=sha(operator)),random_operator=dict(path=str(random),sha256=sha(random)),
        checkpoint=checkpoint,parent_checkpoint=dict(path=str(PARENT),sha256=sha(PARENT)),dev_cases=DEV,development_matrix=MATRIX,
        official_one_shot_script='scripts/stage7_official_validation.py',training_qualified=True,tests=tests)
    with FROZEN.open('x') as f:json.dump(payload,f,indent=2,ensure_ascii=False,allow_nan=False)

if __name__=='__main__':main()
