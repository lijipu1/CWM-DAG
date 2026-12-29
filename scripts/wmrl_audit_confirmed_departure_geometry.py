#!/usr/bin/env python3
"""Check new departure targets against all original4968 observed interventions.

Reconstruct only measured path coordinates, as in the existing coordinate
audit. Check the necessary exit condition before each confirmed first absence.
Stream one original source at a time; preserve all cases, targets and geometry.
This is target consistency, not an independent future-coordinate measurement.
"""
from pathlib import Path
import argparse,ast,copy,gc,hashlib,json,sys
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('code','protocol','label-audit','output'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    for k,v in vars(a).items():setattr(a,k,v.resolve())
    if a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda p:json.loads(Path(p).read_text())
    protocol=load(a.protocol);labels=load(a.label_audit)
    if labels['status']!='complete' or labels['cases']!=4968:raise ValueError('Complete original label audit required')
    if any(sha(p)!=v for p,v in labels['source_sha256'].items()):raise ValueError('Frozen label inputs changed')
    sys.path.insert(0,str(a.code))
    from src.wmrl import action_response as R,confirmed_departure as CD,path_progress as PP,exit_support as ES,graph as G
    if Path(R.__file__).resolve()!=a.code/'src/wmrl/action_response.py':raise ValueError('Wrong model source')
    files=[Path(__file__).resolve(),a.protocol,a.label_audit,*sorted((a.code/'src/wmrl').glob('*.py')),
           a.code/'src/control/conflict_gap_controller.py',*[a.code/p for p in G.geometry_contract()['sha256']]]
    hashes={str(p):sha(p) for p in files};hashes.update(labels['source_sha256'])
    result=dict(status='running',scope=__doc__,source_sha256=hashes,domains={},sources_completed=0,
        cases=0,model_updated=False,development_used=False,blind_used=False)
    def save():
        tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    save()
    try:
        function=next(n for n in ast.parse(Path(R.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='load')
        original=ast.dump(function,include_attributes=False)
        outer=next(n for n in function.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='path')
        outer.body.insert(0,ast.parse("if str(path.parent/'forks.jsonl') != _source_path: continue").body[0])
        fn=copy.deepcopy(function);outer.body.pop(0)
        if ast.dump(function,include_attributes=False)!=original:raise ValueError('Original loader changed')
        ns=dict(R.__dict__);module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))
        exec(compile(module,str(Path(__file__))+'::source_loader','exec'),ns)
        result['original_loader_ast_preserved_except_source_guard']=True
        held=set(protocol['response_held_training_seeds'])
        for root,manifest in protocol['response_manifest'].items():
            domain_cases=0
            for source,digest in manifest['source_sha256'].items():
                ns['_source_path']=source
                done=load(Path(source).parent/'done.json');runtime=Path(done['pair'])/'controlled/runtime'
                for n in ('rl_transitions.npz','rl_vehicle_ids.json','rl_contract.json','conflict_gap_audit.json'):
                    p=runtime/n;hashes[str(p)]=sha(p)
                rows,subset=ns['load'](root,'train',path_progress=True,exit_support=True)
                if subset['source_sha256']!={source:digest}:raise ValueError('Original source changed')
                CD.attach(rows)
                for row in rows:
                    domain=root+('/intervention_held' if row['metadata']['seed'] in held else '/fitting')
                    out=result['domains'].setdefault(domain,dict(cases=0,confirmed_first_departures=0,
                        unknown_origin_events=0,positive_gap_events=0,maximum_gap_m=0.,violations=[]))
                    out['cases']+=1
                    raw=row['target_x'][0];alive=row['target_alive'][0]
                    progress=np.stack([row['prefix_progress'][-1]]*2);lane=np.stack([row['prefix_lane'][-1]]*2)
                    for t in range(1,21):
                        gap=CD.gap(raw,alive,lane,progress,np)
                        allowed=ES.possible(raw,alive,lane,progress,np)
                        if not np.array_equal(gap>0,~allowed):raise ValueError('Auxiliary geometry differs from original exit support')
                        event=row['target_confirmed_departure'][t]>0
                        known=(progress[...,1]>.5)&(lane>=0)&(alive>0)
                        out['confirmed_first_departures']+=int(event.sum())
                        out['unknown_origin_events']+=int((event&~known).sum())
                        bad=event&(gap>0)
                        out['positive_gap_events']+=int(bad.sum())
                        if bad.any():
                            out['maximum_gap_m']=max(out['maximum_gap_m'],float(gap[bad].max()*100))
                            out['violations'].append(dict(case=row['metadata'],step=t,gaps_m=(gap[bad]*100).tolist()))
                        raw=row['target_x'][t];alive=row['target_alive'][t]
                        progress=PP.advance(progress,raw,alive,.4,np)
                domain_cases+=len(rows);result['cases']+=len(rows);result['sources_completed']+=1
                del rows;gc.collect()
                if result['sources_completed']%25==0:save();print(json.dumps(dict(sources=result['sources_completed'],cases=result['cases'])),flush=True)
            if domain_cases!=manifest['cases']:raise ValueError('Incomplete source population')
        if result['cases']!=4968:raise ValueError('Complete original4968 cases required')
        totals={k:sum(d[k] for d in result['domains'].values()) for k in ('cases','confirmed_first_departures','unknown_origin_events','positive_gap_events')}
        totals['maximum_gap_m']=max(d['maximum_gap_m'] for d in result['domains'].values())
        if any(sha(p)!=v for p,v in hashes.items()):raise ValueError('Frozen diagnostic input changed')
        result.update(status='complete',totals=totals,targets_consistent=totals['positive_gap_events']==0 and totals['unknown_origin_events']==0)
        save();print(json.dumps(totals),flush=True)
    except BaseException as error:
        result.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
