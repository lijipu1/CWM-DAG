"""Check the selected GPU model on the complete registered training suite."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage8_gpu_finetune import OUT,EXPERIMENT,ARM,selected_inputs
from scripts.stage8_train_benchmark import TRAIN,run_pair,environment
from scripts.stage8_operator_evolution import aggregate,folder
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
    # Step 4 explicitly authorizes evaluation on absolute safety; report the
    # stronger training objective separately instead of pretending it passed.
    result['qualified_for_frozen_dev']=result['absolute_safety_qualified']
    result['training_mean_improvement_passed']=result['negative_mean_cases']==len(TRAIN)
    result['full_training_qualification_passed']=(result['absolute_safety_qualified']
        and result['training_mean_improvement_passed'])
    result['strict_tail_target_passed']=result['no_regression_pass_cases']>=6
    write(OUT/'flagship_training_qualification.json',result)

if __name__=='__main__':main()
