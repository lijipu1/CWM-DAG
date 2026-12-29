#!/usr/bin/env python3
"""Fixed-clock, all-option intervention data from complete zero-policy replays.

No outcome-based selection is used. Train/development seeds are separate and
empty opportunities and failed probes remain in the manifest. These eight-second
traces supervise dynamics, never final-return or safety acceptance labels.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,hashlib,json,multiprocessing as mp,shutil,sys,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_fork_collect import probe_one,ENTITY_OPTIONS
TRAIN=set(range(1001,1025))|set(range(1049,1061));DEV=set(range(1061,1073))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--teacher',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--times',type=float,nargs='+',default=[250.])
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--training-only',action='store_true',help='Collect every training seed at the fixed clocks; do not access development or blind pairs')
    ap.add_argument('--hold',type=float,default=.4,help='Hold the same admissible request for this many seconds; original one-step default remains .4')
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.workers<1 or len(set(a.times))!=len(a.times) or any(t<32*.4 or abs(t/.4-round(t/.4))>1e-5 for t in a.times):
        raise ValueError('Require distinct policy decision times with a full preceding history')
    if not .4<=a.hold<=8 or abs(a.hold/.4-round(a.hold/.4))>1e-5:
        raise ValueError('Intervention duration must be a whole number of decisions within the recorded horizon')
    jobs=[]
    for split,seeds in [('train',TRAIN),('development',DEV)]:
        if a.training_only and split!='train':continue
        for flow,pen in [(1000,40),(1400,60)]:
            for seed in sorted(seeds):
                matches=[root/f'f{flow}/penetration_{pen:03d}/seed_{seed}' for root in a.teacher]
                matches=[p for p in matches if (p/'controlled_config.yaml').exists()]
                if len(matches)!=1:raise ValueError(f'Require one full simulator teacher for {flow}/{pen}/{seed}: {matches}')
                pair=matches[0];spec=json.loads((pair.parents[1]/'run_spec.json').read_text());gap=spec['gap_config']
                if (gap.get('rl_policy_path') or gap.get('rl_explore_std',0)!=0 or gap.get('rl_explore_gate',0)!=0
                    or not gap.get('rl_bilateral_enabled') or gap.get('rl_interval_s')!=.4):
                    raise ValueError('Require the complete zero-policy bilateral teacher')
                if not json.loads((pair/'paired_comparison.json').read_text())['eligible_for_aggregate']:
                    raise ValueError(f'Incomplete source {pair}')
                for t in sorted(a.times):
                    out=a.output/split/f'f{flow}_p{pen}'/f'seed_{seed}'/f't{t:g}'
                    jobs.append((pair,out,gap,20.,8.4,t,t,a.hold))
    a.output.mkdir(parents=True)
    save=lambda name,v:(a.output/name).write_text(json.dumps(v,indent=2)+'\n')
    sources=[Path(__file__),ROOT/'scripts/wmrl_fork_collect.py',ROOT/'scripts/cf_fork_probe.py',
             *sorted((ROOT/'src/evaluation').glob('counterfactual*.py'))]
    protocol=dict(teacher=[str(p.resolve()) for p in a.teacher],times=a.times,horizon=8.4,hold=a.hold,
        options=ENTITY_OPTIONS,training_seeds=sorted(TRAIN),development_seeds=[] if a.training_only else sorted(DEV),
        training_only=a.training_only,
        selection='fixed times, all options for each eligible selected vehicle; no outcome filtering',
        formal_acceptance_evaluated=False,blind_data_used=False,
        jobs=[dict(pair=str(j[0]),output=str(j[1])) for j in jobs],
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    save('protocol.json',protocol)
    for p in sources:
        dest=a.output/'code_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    results=[];failures=[]
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        futures={pool.submit(probe_one,j):j for j in jobs}
        for future in as_completed(futures):
            job=futures[future]
            try:row=dict(output=str(job[1]),result=future.result())
            except Exception as error:row=dict(output=str(job[1]),error=repr(error),traceback=traceback.format_exc());failures.append(row)
            results.append(row);save('results.json',results);print(json.dumps(row),flush=True)
    save('summary.json',dict(submitted=len(jobs),completed=len(results)-len(failures),failures=failures))
    if failures:raise RuntimeError(f'{len(failures)} failed probes retained')


if __name__=='__main__':main()
