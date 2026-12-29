"""Revalidate the physical 150 m detector without overwriting earlier trials."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage11_native_ssm import launch_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
from scripts.stage12_benchmark import EVIDENCE,OUT,write,sha,case_name


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true')
    parser.add_argument('--case',nargs=3,type=float);parser.add_argument('--group')
    args=parser.parse_args()
    if args.worker:
        from scripts.stage12_native import run
        case=(int(args.case[0]),args.case[1],int(args.case[2]))
        print(json.dumps(run(case,'Max-Pressure',group=args.group)),flush=True);return
    jobs=[((q,p,2102),'pressure_development_v2') for q in range(800,3001,200) for p in (.1,.2,.4,.6,.8,1.)]
    jobs += [((q,1.,s),'pressure_peak_v2') for q in (2400,2600,2800,3000) for s in (42,73)]
    registration=EVIDENCE/'pressure_detector_validation_registration.json'
    source=sha(ROOT/'src/baselines/max_pressure_signal.py')
    payload=dict(source_sha256=source,cases=jobs,detection_m=150.,incoming='Live remaining route distance, one count per vehicle',outgoing='Receiving physical road continuations, stopped at a genuine downstream branching junction')
    if registration.exists():assert json.loads(registration.read_text())==json.loads(json.dumps(payload))
    else:write(registration,payload)
    def launch(job):
        case,group=job;target=OUT/group/case_name(case)/'Max-Pressure/0/complete.json'
        if target.exists():return 0
        with (EVIDENCE/'logs'/f'{group}_{case_name(case)}.log').open('x') as log,worker_admission():
            child=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--worker','--case',*map(str,case),'--group',group],
                env=dict(os.environ,**worker_environment(),**launch_environment()),stdout=log,stderr=subprocess.STDOUT)
        return child.wait()
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        with ThreadPoolExecutor(max_workers=6) as pool:codes=list(pool.map(launch,jobs))
    for group,expected in [('pressure_development_v2',72),('pressure_peak_v2',8)]:
        rows=[json.loads((OUT/g/case_name(c)/'Max-Pressure/0/complete.json').read_text()) for c,g in jobs if g==group]
        write(EVIDENCE/f'{group}_gate.json',dict(passed=len(rows)==expected and all(r['eligible'] and r['command_audit']=={'ICV':0,'HDV':0} for r in rows),expected=expected,results=rows,source_sha256=source,returncodes=codes))
    assert all(c==0 for c in codes)


if __name__=='__main__':main()
