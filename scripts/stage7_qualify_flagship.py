"""Check the selected GPU model on the complete registered training suite."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage7_gpu_finetune import OUT,EXPERIMENT,ARM,selected_inputs
from scripts.stage7_train_benchmark import TRAIN,run_pair,environment
from scripts.stage7_operator_evolution import aggregate,folder
from scripts.stage7_tail_diagnosis import sha,write

def main():
    environment(True)
    selection=json.loads((OUT/'checkpoint_selection.json').read_text())
    checkpoint=Path(selection['path']);assert sha(checkpoint)==selection['sha256']
    assert all(sha(p)==h for p,h in json.loads((OUT/'training_frozen_inputs.json').read_text())['files'].items())
    operator,config=selected_inputs();raw=json.loads(config.read_text());raw['wm_counterfactual_scorer_enabled']=True
    from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
    ranker=LiveDreamerRanker(checkpoint,ROOT,platform='cuda',expected_sha256=sha(checkpoint))
    root=OUT/'qualification'
    for case in TRAIN:
        if (folder(root,case,ARM)/'metrics.json').exists():continue
        run_pair(root,case[0],case[2],ARM,operator,case[1],overrides=raw,live_ranker=ranker)
    result=aggregate(root,ARM,EXPERIMENT/'train')
    result['qualified_for_frozen_dev']=(result['six_safety_pass_cases']==len(TRAIN)
        and result['stage_acceptance_pass_cases']==len(TRAIN)
        and result['no_regression_pass_cases']==len(TRAIN))
    write(OUT/'flagship_training_qualification.json',result)

if __name__=='__main__':main()
