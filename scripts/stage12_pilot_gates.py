"""Explicit pilot gates; missing data cannot be counted as a pass."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import OUT,EVIDENCE,case_name,write
from scripts.stage11_resources import protect_worker,wait_for_memory


def a2(group):
    selection=EVIDENCE/'pilot_a2_signal_selection.json'
    selected=json.loads(selection.read_text())['selected'] if selection.exists() else {}
    rows=[]
    for q in (2400,2600,2800,3000):
        for seed in (42,73):
            case=(q,1.,seed);folder=OUT/group/case_name(case)
            paths={'CWM-DAG':folder/'CWM-DAG/complete.json',
                   'Max-Pressure':folder/'Max-Pressure/0/complete.json'}
            if str(q) in selected:
                paths['Signal-Control']=OUT/'pilot_a2_v4'/case_name(case)/'Signal-Control'/str(selected[str(q)]['index'])/'complete.json'
            runs={m:json.loads(p.read_text()) for m,p in paths.items() if p.exists()}
            complete=len(runs)==3
            valid=complete and all(r['completed']==r['generated_population'] for r in runs.values())
            if valid:
                own=runs['CWM-DAG']
                valid=own['icv_collisions']==0 and own['hdv_control_commands']==0
                valid &= all(runs[m]['total_collisions']==0 and runs[m]['command_audit']=={'ICV':0,'HDV':0}
                             for m in ('Signal-Control','Max-Pressure'))
                valid &= len({r['route_sha256'] for r in runs.values()})==1
            differences={m:{k:r['All'][k]-runs['CWM-DAG']['All'][k]
                           for k in ('waiting_time','time_loss')}
                         for m,r in runs.items() if m!='CWM-DAG' and 'CWM-DAG' in runs}
            dominates=complete and all(v>=0 for d in differences.values() for v in d.values())
            rows.append(dict(case=case,complete=complete,safety_and_population_passed=bool(valid),
                baseline_minus_cwm_s=differences,passed=bool(valid and dominates),runs=runs,
                source_paths={m:str(p.relative_to(ROOT)) for m,p in paths.items()}))
    result=dict(gate='A2',group=group,complete=all(r['complete'] for r in rows),
                passed=all(r['passed'] for r in rows),scenarios=rows,
                interpretation='Nonnegative differences favor CWM-DAG. Both metrics must pass each seed against both signals.')
    write(EVIDENCE/(group+'_gate.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k!='scenarios'}))
    return result


if __name__=='__main__':
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--group',default='pilot_a2_v4')
    a2(parser.parse_args().group)
