"""Disjoint-seed paired probe of an existing finite RL delay contract.

Only this process's configuration adapter is overlaid. Frozen source and policy
weights remain untouched, and these runs never enter the official comparison.
"""
from pathlib import Path
import argparse,os,sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import episode_scratch


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('reference',choices=('receding_v2','admission_v3'))
    args=parser.parse_args();os.environ.update(worker_environment())
    os.environ['JAX_PLATFORMS']='cpu'
    cache=Path('/tmp/stage12_work')/('rl_contract_cache_'+args.reference+'_'+str(os.getpid()))
    with episode_scratch(cache):
        cache.mkdir();os.environ['JAX_COMPILATION_CACHE_DIR']=str(cache)
        from scripts import stage12_m2_benchmark as benchmark
        from scripts import stage12_config as config
        from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write,case_name
        frozen=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
        assert all(sha(ROOT/name)==digest for name,digest in frozen['files'].items())
        case=(800,.6,2201)
        assert case in [tuple(c) for c in json.loads((EVIDENCE/'development_plan.json').read_text())['cases']]
        group='rl_contract_'+args.reference
        original_cases=benchmark.registered_cases
        benchmark.registered_cases=lambda name:(case,) if name==group else original_cases(name)
        original_config=config.calibrated_gap_config
        baseline=original_config('SAC');assert baseline.get('rl_delay_reference','receding_v2')=='receding_v2'
        def overlay(method):
            raw=original_config(method);assert method=='SAC'
            raw['rl_delay_reference']=args.reference
            return raw
        config.calibrated_gap_config=overlay
        from src.baselines.rl_marl_baselines import Learner
        checkpoint=EVIDENCE/'rl_training/SAC/checkpoint.pkl'
        learner=Learner('SAC',seed=2101,require_gpu=False,
            diagnostic_dir=EVIDENCE/'rl_contract_diagnostic'/args.reference)
        learner.load(checkpoint)
        result=benchmark.run(case,'SAC',group=group,learner=learner,training=False)
        write(EVIDENCE/'rl_contract_diagnostic'/(args.reference+'.json'),dict(
            case=case,reference=args.reference,controller_sha256=frozen['controller_sha256'],
            checkpoint_sha256=sha(checkpoint),frozen_inputs_sha256=sha(EVIDENCE/'frozen_before_eval.json'),
            diagnostic_source_sha256=sha(__file__),baseline_configuration=baseline,
            overlay_configuration=overlay('SAC'),result=result,
            declaration='Disjoint development seed; unchanged policy weights; no fitting; only the existing delay-reference option differs. No official evaluation result is replaced.'))


if __name__=='__main__':main()
