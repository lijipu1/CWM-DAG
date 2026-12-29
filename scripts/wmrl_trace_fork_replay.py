#!/usr/bin/env python3
"""Locate the first physical divergence between a live run and a teacher restart."""
from pathlib import Path
import argparse, hashlib, json, sys,xml.etree.ElementTree as ET
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.cf_fork_probe import run_probe
from src.evaluation.counterfactual_fork import Branch


def snapshot(_controller,lib,_now):
    return {v:dict(lane=lib.vehicle.getLaneID(v),position=lib.vehicle.getLanePosition(v),
                   speed=lib.vehicle.getSpeed(v),speed_factor=lib.vehicle.getSpeedFactor(v))
            for v in lib.vehicle.getIDList()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pair',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/wmrl/entity_graph_zero.yaml')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--time',type=float,default=120.)
    ap.add_argument('--horizon',type=float,default=180.)
    ap.add_argument('--analyze-existing',action='store_true')
    a=ap.parse_args()
    if a.output.exists() and not a.analyze_existing:raise FileExistsError('Keep existing replay trace')
    main_trace={}
    def planner(controller,now,lib):
        if a.time-1e-6<=now<=a.time+a.horizon+1e-6:
            main_trace[round(now,2)]=snapshot(controller,lib,now)
        return [Branch('teacher_a',meta=dict(option='teacher')),Branch('teacher_b',meta=dict(option='teacher'))] if abs(now-a.time)<1e-6 else []
    if a.analyze_existing:
        main_trace={float(k):v for k,v in json.loads((a.output/'main_trace.json').read_text()).items()}
    else:
        run_probe(a.pair,a.output,yaml.safe_load(a.config.read_text()),planner=planner,horizon_s=a.horizon,
                  track=snapshot,state_precision=17)
        (a.output/'main_trace.json').write_text(json.dumps(main_trace)+'\n')
    record=json.loads((a.output/'forks.jsonl').read_text());branches=record['branches']
    if branches[0]['trace']!=branches[1]['trace']:raise ValueError('Restart repetitions differ')
    first=None;first_by_field={};count=0
    arrivals=[float(r.attrib['arrival']) for r in ET.parse(a.output/'controlled/tripinfo.xml').getroot().findall('tripinfo')]
    for row in branches[0]['trace']:
        t=row['t'];observed={k:v for k,v in row.items() if k!='t'}
        if t in main_trace:expected=main_trace[t]
        elif t>max(main_trace) and arrivals and min(arrivals)>=0 and max(arrivals)<=t+1e-6:expected={}
        else:raise ValueError('Missing live main trace before verified demand completion')
        diff=[]
        for v in sorted(set(expected)|set(observed)):
            if v not in expected or v not in observed:
                diff.append(dict(vehicle_id=v,field='presence',main=v in expected,restart=v in observed));continue
            for key in expected[v]:
                x,y=expected[v][key],observed[v][key]
                mismatch=x!=y if isinstance(x,str) else abs(x-y)>1e-8
                if mismatch:diff.append(dict(vehicle_id=v,field=key,main=x,restart=y))
        if diff:
            count+=1
            if first is None:first=dict(time=t,differences=diff)
            for d in diff:first_by_field.setdefault(d['field'],dict(time=t,**d))
    result=dict(first_divergence=first,first_by_field=first_by_field,divergent_frames=count,
                frames=len(branches[0]['trace']),teacher_repetitions_equal=True,state_precision=17,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'trace_report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
