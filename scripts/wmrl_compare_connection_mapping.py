#!/usr/bin/env python3
"""Full-trip SUMO control for an explicitly versioned lane-identity repair."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--teachers',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--seeds',type=int,nargs='+',default=[1001,1002,1003])
    ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.workers<1 or len(set(a.seeds))!=len(a.seeds):raise ValueError('Positive workers and unique seeds required')
    if not set(a.seeds)<=set(range(1001,1025))|set(range(1049,1061)):
        raise ValueError('This diagnostic uses training seeds only')
    a.output.mkdir(parents=True)
    source={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('src','scripts') for p in sorted((ROOT/folder).rglob('*.py'))}
    for name in source:
        target=a.output/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    state=dict(status='running',scope='predeclared full-trip training diagnostic; not formal acceptance or actor training',
        seeds=a.seeds,flows=[1000,1400],penetration=.4,source_sha256=source,stages=[])
    save=lambda:(a.output/'state.json').write_text(json.dumps(state,indent=2)+'\n')
    verify=lambda:all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in source.items())
    save()
    try:
        for flow in state['flows']:
            spec=json.loads((a.teachers/f'f{flow}/run_spec.json').read_text())
            for mapping in ('legacy_index_v1','topology_v1'):
                config=dict(spec['gap_config'],connection_mapping=mapping)
                path=a.output/f'f{flow}_{mapping}.json';path.write_text(json.dumps(config,indent=2)+'\n')
                out=a.output/f'f{flow}_{mapping}'
                cmd=[sys.executable,str(ROOT/'scripts/run_conflict_gap_matrix.py'),
                    '--output',str(out),'--output-root',str(a.output),
                    '--curriculum-config',spec['curriculum_config'],'--target-flow',str(flow),
                    '--penetrations','.4','--seeds',*map(str,a.seeds),'--gap-config',str(path),
                    '--workers',str(min(len(a.seeds),a.workers)),'--isolate-episodes']
                entry=dict(flow=flow,mapping=mapping,command=cmd,config_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                state['stages'].append(entry);save()
                if not verify():raise ValueError('Experiment source changed')
                with (a.output/f'f{flow}_{mapping}.log').open('x') as log:
                    result=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
                entry['returncode']=result.returncode;save()
                if result.returncode:raise RuntimeError('SUMO matrix failed')
                if not verify():raise ValueError('Experiment source changed')
        state.update(status='complete',finished_at=time.time());save()
    except Exception as e:
        state.update(status='failed',error=repr(e));save();raise


if __name__=='__main__':main()
