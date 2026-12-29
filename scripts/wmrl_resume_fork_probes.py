#!/usr/bin/env python3
"""Resume a fixed short-fork schedule without overwriting completed/failed data."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,multiprocessing as mp,sys,hashlib
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_fork_collect import probe_one
from src.control.conflict_gap_controller import ConflictGapConfig
from dataclasses import asdict


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots',type=Path,nargs='+',required=True)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/wmrl/entity_graph_zero.yaml')
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--time',type=float,default=250.);ap.add_argument('--horizon',type=float,default=60.)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    gap=yaml.safe_load(a.config.read_text());clock=float(gap['rl_interval_s'])
    if a.workers<1 or a.horizon<=0 or abs(a.time/clock-round(a.time/clock))>1e-6:raise ValueError('Invalid schedule')
    expected=asdict(ConflictGapConfig.from_mapping(gap));jobs=[];skipped=[]
    for root in a.roots:
        for pair in sorted(root.glob('teacher/f*/penetration_*/seed_*')):
            spec=json.loads((pair.parents[1]/'run_spec.json').read_text())
            if asdict(ConflictGapConfig.from_mapping(spec['gap_config']))!=expected:
                raise ValueError('Teacher policy differs from requested probe')
            out=root/'forks'/pair.parents[1].name/pair.name
            if (out/'done.json').exists() or (out/'no_candidate.json').exists():
                skipped.append(str(out));continue
            if out.exists():
                suffix=1
                while (out/f'retry_{suffix}').exists():
                    previous=out/f'retry_{suffix}'
                    if (previous/'done.json').exists() or (previous/'no_candidate.json').exists():
                        skipped.append(str(previous));break
                    suffix+=1
                else:
                    jobs.append((pair,out/f'retry_{suffix}',gap,20.,a.horizon,a.time,a.time,clock))
            else:jobs.append((pair,out,gap,20.,a.horizon,a.time,a.time,clock))
    a.output.mkdir(parents=True)
    protocol=dict(time=a.time,horizon=a.horizon,hold=clock,skipped=skipped,
        jobs=[dict(pair=str(j[0]),output=str(j[1])) for j in jobs],
        config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
        code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'scripts/wmrl_fork_collect.py']})
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    failures=[];results=[]
    with ProcessPoolExecutor(a.workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        futures={pool.submit(probe_one,job):job for job in jobs}
        for future in as_completed(futures):
            job=futures[future]
            try:row=dict(output=str(job[1]),result=future.result())
            except Exception as error:
                row=dict(output=str(job[1]),error=repr(error));failures.append(row)
            results.append(row);print(json.dumps(row),flush=True)
            (a.output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    if failures:raise RuntimeError(f'{len(failures)} probes failed; all submitted jobs retained')


if __name__=='__main__':main()
