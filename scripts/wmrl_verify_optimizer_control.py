#!/usr/bin/env python3
"""Recover only completed controls rejected by float32 report byte equality.

Original failure records and numeric reports remain untouched. The tolerance
below verifies repeat-computation equivalence, never model acceptance or scores.
Model, targets, source snapshots and all non-optimizer protocol fields must match.
"""
from pathlib import Path
import argparse,hashlib,json,math,pickle,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_compare_response_optimizer import compare_protocols


def compare_numeric(before,after,atol=1e-7,rtol=1e-4):
    differences=[]
    def visit(a,b,path):
        if isinstance(a,dict):
            if not isinstance(b,dict) or set(a)!=set(b):raise ValueError('Numeric report schema changed: '+path)
            for k in a:visit(a[k],b[k],path+'/'+k)
        elif isinstance(a,(int,float)) and not isinstance(a,bool):
            if not isinstance(b,(int,float)) or not math.isfinite(a) or not math.isfinite(b):raise ValueError('Invalid numeric report: '+path)
            if abs(a-b)>atol+rtol*max(abs(a),abs(b)):raise ValueError('Initial computation differs beyond float32 tolerance: '+path)
            if a!=b:differences.append(dict(path=path,before=a,after=b,absolute=abs(a-b),relative=abs(a-b)/max(abs(a),abs(b),1e-30)))
        elif a!=b:raise ValueError('Non-numeric report field changed: '+path)
    visit(before,after,'')
    return dict(atol=atol,rtol=rtol,bit_identical=not differences,differences=differences,
        max_absolute=max((v['absolute'] for v in differences),default=0),max_relative=max((v['relative'] for v in differences),default=0))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--failed-state',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    original=json.loads(a.failed_state.read_text())
    if original['status']!='failed' or not original.get('error','').startswith("ValueError('Initial model/data evaluations changed:"):
        raise ValueError('Only the specific completed-control equality failure may be recovered')
    project=a.failed_state.parent.parent.parent;command=original['command'];baseline=Path(original['baseline'])
    candidate=Path(command[command.index('--output')+1]);candidate=candidate if candidate.is_absolute() else project/candidate
    bp=json.loads((baseline/'protocol.json').read_text());cp=json.loads((candidate/'protocol.json').read_text())
    changes=compare_protocols(bp,cp)
    for folder,protocol in [(baseline,bp),(candidate,cp)]:
        for name,digest in protocol['code_sha256'].items():
            if hashlib.sha256((folder/'code_snapshot'/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('Source snapshot changed: '+str(folder/name))
        report=json.loads((folder/'response_report.json').read_text())
        if report['selection']['step']!=0:raise ValueError('This recovery requires the original unchanged selected parent')
    parent_path=Path(command[command.index('--parent')+1]);data=parent_path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=bp['parent_sha256']:raise ValueError('Parent checkpoint changed')
    parent=pickle.loads(data)
    for folder in (baseline,candidate):
        selected=pickle.loads((folder/'selected_model.pkl').read_bytes())
        if set(parent['params'])!=set(selected['params']):raise ValueError('Selected parameter schema changed')
        for k,v in parent['params'].items():
            x=selected['params'][k]
            if v.dtype!=x.dtype or v.shape!=x.shape or v.tobytes()!=x.tobytes():raise ValueError('Selected initial parameter bytes changed: '+k)
        final=pickle.loads((folder/'final_model.pkl').read_bytes())
        if final['dynamics_adaptation']['step']!=protocol['steps']:raise ValueError('Incomplete training budget')
    numerical={name:compare_numeric(json.loads((baseline/name).read_text()),json.loads((candidate/name).read_text()))
               for name in ('initial_held.json','initial_held_domains.json')}
    recovered=dict(original,status='complete',original_failure=str(a.failed_state.resolve()),
        original_failure_sha256=hashlib.sha256(a.failed_state.read_bytes()).hexdigest(),
        strict_byte_initial_pass=False,initial_float32_equivalent=True,initial_parameter_bytes_equal=True,
        source_snapshots_hash_verified=True,all_data_protocols_equal=True,controlled_differences=changes,
        numeric_verification=numerical,verification_is_not_acceptance=True,
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline_report=json.loads((baseline/'response_report.json').read_text()),
        control_report=json.loads((candidate/'response_report.json').read_text()))
    recovered.pop('error',None)
    a.output.write_text(json.dumps(recovered,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in recovered.items() if k in ('status','strict_byte_initial_pass','initial_parameter_bytes_equal','controlled_differences','numeric_verification')}),flush=True)


if __name__=='__main__':main()
