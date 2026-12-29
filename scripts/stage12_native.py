"""Native signal trials with full generated denominators and explicit clearance."""
from pathlib import Path
import argparse
import gzip
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import OUT,EVIDENCE,config_for,case_name,sha,write,demand
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_resources import episode_scratch,archive_failure
from scripts.stage12_signal import GRID,timing_xml,phase_verification


def prepare(case):
    import yaml
    from src.traffic.config import load_traffic_config
    from src.traffic.route_generator import generate_routes
    dest=demand(case)
    manifest=dest/'manifest.json'
    if manifest.exists():
        info=json.loads(manifest.read_text())
        assert all(sha(dest/'demand'/name)==digest for name,digest in info['sha256'].items())
        return info
    (dest/'demand').mkdir(parents=True,exist_ok=True)
    raw=config_for(case,dest)
    path=dest/'config.yaml';path.write_text(yaml.safe_dump(raw,sort_keys=False))
    generate_routes(load_traffic_config(path,ROOT))
    info=dict(case=case,sha256={p.name:sha(p) for p in (dest/'demand').iterdir()},
        generated_population=len(ET.parse(dest/'demand/traffic.rou.xml').getroot().findall('vehicle')))
    write(manifest,info)
    return info


def run(case,method,parameters=None,group='signal_pilot',index=0):
    import libsumo
    from scripts.stage11_benchmark import VehicleCommandAudit
    from scripts.stage11_native_ssm import validate_command,counter as native_counter
    from src.env.sumo_options import surrogate_safety_options
    from src.traffic.config import load_traffic_config
    from src.baselines.max_pressure_signal import MaxPressureSignal
    wait_for_memory()
    manifest=prepare(case)
    target=OUT/group/case_name(case)/method/str(index)
    if (target/'complete.json').exists():
        return json.loads((target/'complete.json').read_text())
    target.mkdir(parents=True,exist_ok=False)
    scratch=Path('/tmp/stage12_work')/f'{group}_{case_name(case)}_{method}_{index}_{os.getpid()}'
    with episode_scratch(scratch):
        scratch.mkdir(parents=True)
        try:
            route=scratch/'traffic.rou.xml'
            shutil.copyfile(demand(case)/'demand/traffic.rou.xml',route)
            assert sha(route)==manifest['sha256']['traffic.rou.xml']
            command=['sumo','-n',str(ROOT/'data/sumo/chongqing_full_signal82.net.xml'),'-r',str(route),
                '-b','0','-e','840','--step-length','.2','--seed',str(case[2]),'--no-step-log','true',
                '--tripinfo-output',str(scratch/'tripinfo.xml'),'--tripinfo-output.write-unfinished','true',
                '--collision-output',str(scratch/'collisions.xml'),'--time-to-teleport','-1',
                '--collision.check-junctions','true','--error-log',str(scratch/'sumo_stderr.log')]
            config=load_traffic_config(demand(case)/'config.yaml',ROOT)
            command+=surrogate_safety_options(config.raw,scratch)
            if method=='Signal-Control':
                timing_xml(parameters,scratch/'timing.add.xml')
                command+=['--additional-files',str(scratch/'timing.add.xml')]
            elif method!='Max-Pressure':
                raise ValueError(method)
            validate_command(command)
            write(scratch/'simulation_command.json',command)
            audit={'HDV':0,'ICV':0};original=libsumo.vehicle
            libsumo.vehicle=VehicleCommandAudit(original,audit)
            start=time.time()
            write(target/'started.json',dict(time=start,case=case,method=method,parameters=parameters,
                source_sha256=sha(Path(__file__)),scratch_path=str(scratch),worker_pid=os.getpid()))
            initial=native_counter()
            try:
                libsumo.start(command)
                if method=='Max-Pressure':
                    signal=MaxPressureSignal(libsumo)
                    while libsumo.simulation.getTime()<840 and libsumo.simulation.getMinExpectedNumber()>0:
                        signal.step();libsumo.simulationStep()
                    write(scratch/'signal_transitions.json',signal.transitions)
                else:
                    libsumo.trafficlight.setProgram('82','stage12_tuned')
                    libsumo.simulationStep(840.)
            finally:
                libsumo.close();libsumo.vehicle=original
            trips=list(ET.parse(scratch/'tripinfo.xml').getroot().iter('tripinfo'))
            collisions=list(ET.parse(scratch/'collisions.xml').getroot().iter('collision'))
            n=manifest['generated_population']
            complete=sum(float(t.get('arrival','-1'))>=0 for t in trips)
            result=dict(case=case,method=method,parameters=parameters,completed=complete,
                generated_population=n,reported_population=len(trips),total_collisions=len(collisions),
                command_audit=audit,seconds=time.time()-start,
                All={k:sum(float(t.get(a,'0')) for t in trips)/n for k,a in
                     (('waiting_time','waitingTime'),('time_loss','timeLoss'))},
                route_sha256=manifest['sha256']['traffic.rou.xml'],
                compacted_encounter_updates=native_counter()-initial if initial is not None else None)
            assert audit=={'HDV':0,'ICV':0}
            # Missing/not-departed vehicles remain in n; eligibility requires all n arrivals.
            result['eligible']=complete==n and len(collisions)==0 and len(trips)==n
            for name in ('tripinfo.xml','ssm.xml'):
                p=scratch/name
                if p.exists():
                    with p.open('rb') as a,gzip.open(str(p)+'.gz','wb') as b:shutil.copyfileobj(a,b)
                    p.unlink()
            hashes={str(p.relative_to(scratch)):sha(p) for p in scratch.rglob('*') if p.is_file()}
            shutil.copytree(scratch,target,dirs_exist_ok=True)
            assert all(sha(target/name)==digest for name,digest in hashes.items())
            write(target/'copy_verification.json',dict(verified=True,sha256=hashes,scratch_path=str(scratch)))
            write(target/'complete.json',result)
            return result
        except BaseException as exc:
            archive_failure(scratch,target,exc)
            raise


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--case',nargs=3,type=float,required=True)
    parser.add_argument('--method',choices=('Signal-Control','Max-Pressure'),required=True)
    parser.add_argument('--index',type=int,default=0);parser.add_argument('--group',default='signal_pilot')
    parser.add_argument('--tune',action='store_true')
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args();case=(int(args.case[0]),args.case[1],int(args.case[2]))
    assert 0<=args.shard<args.shards
    indices=range(args.shard,len(GRID),args.shards) if args.tune else [args.index]
    for index in indices:
        print(json.dumps(run(case,args.method,GRID[index] if args.method=='Signal-Control' else None,
                             args.group,index)),flush=True)


if __name__=='__main__':main()
