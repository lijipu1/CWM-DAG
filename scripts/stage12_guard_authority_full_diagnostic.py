"""Full-model counterpart of the isolated physical-authority diagnostic."""
from pathlib import Path
import argparse,hashlib,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    p=argparse.ArgumentParser();p.add_argument('--case',nargs=3,type=float,required=True);args=p.parse_args()
    from scripts import stage12_benchmark as b
    from scripts.stage12_guard_authority_diagnostic import enforce_guard_authority
    from scripts.stage12_resources import ResourceMonitor
    from src.control.conflict_gap_controller import ConflictGapController
    from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
    original=ConflictGapController.execute
    def execute(self,api,now):
        result=original(self,api,now);enforce_guard_authority(self,api);return result
    ConflictGapController.execute=execute
    source=ROOT/'src/control/conflict_gap_controller.py'
    inputs={str(p.relative_to(ROOT)):b.sha(p) for p in
        (source,Path(__file__),ROOT/'scripts/stage12_guard_authority_diagnostic.py')}
    effective=hashlib.sha256(repr(sorted(inputs.items())).encode()).hexdigest()
    original_sha=b.sha
    b.sha=lambda path:effective if Path(path).resolve()==source.resolve() else original_sha(path)
    case=(int(args.case[0]),args.case[1],int(args.case[2]));group='guard_authority_full_diagnostic_v1'
    checkpoint=ROOT/'outputs/stage2_scorer/production_checkpoint.pkl'
    ranker=LiveDreamerRanker(checkpoint,ROOT,platform='cpu',expected_sha256=original_sha(checkpoint))
    b.write(b.EVIDENCE/(group+'_'+b.case_name(case)+'_inputs.json'),dict(time=time.time(),case=case,
        source_sha256=inputs,effective_controller_sha256=effective,world_model_ranker_attached=True,
        checkpoint_sha256=original_sha(checkpoint),supervisor_unchanged=True,official_evaluation=False))
    with ResourceMonitor(b.EVIDENCE/'resource_samples.jsonl'):b.run(case,'CWM-DAG',ranker=ranker,group=group)


if __name__=='__main__':main()
