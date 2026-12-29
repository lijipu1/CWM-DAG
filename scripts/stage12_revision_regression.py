"""Canonical full-model regression for newly exposed guarded-stop cases."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory();p=argparse.ArgumentParser();p.add_argument('--case',nargs=3,type=float,required=True);args=p.parse_args()
    from scripts import stage12_benchmark as b
    from scripts.stage12_resources import ResourceMonitor
    from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
    b.environment(False)
    case=(int(args.case[0]),args.case[1],int(args.case[2]));assert case in ((2200,.2,73),(2400,.2,73))
    cp=ROOT/'outputs/stage2_scorer/production_checkpoint.pkl'
    ranker=LiveDreamerRanker(cp,ROOT,platform='cpu',expected_sha256=b.sha(cp))
    b.write(b.EVIDENCE/('guard_authority_regression_'+b.case_name(case)+'_inputs.json'),dict(time=time.time(),case=case,
        controller_sha256=b.sha(ROOT/'src/control/conflict_gap_controller.py'),world_model_ranker_attached=True,
        configuration_source_sha256=b.sha(ROOT/'scripts/stage12_config.py'),supervisor_unchanged=True,official_evaluation=False))
    with ResourceMonitor(b.EVIDENCE/'resource_samples.jsonl'):
        result=b.run(case,'CWM-DAG',ranker=ranker,group='guard_authority_regression_v2')
    assert result['completed']==result['generated_population'] and result['icv_collisions']==0


if __name__=='__main__':main()
