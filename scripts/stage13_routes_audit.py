"""Audit paired demand bytes and nominal versus realized approach/turn shares."""
from pathlib import Path
import sys,collections,math,xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *

def main():
    import yaml
    environment();memory_gate()
    jobs=json.loads((EVIDENCE/'protocol.json').read_text())['jobs'];records={};cache={}
    for job in jobs:
        directory=OUT/job['group']/case_name(job['case'])/job['method']
        complete=json.loads((directory/'complete.json').read_text())
        source=ROOT/complete['reused_from'] if complete.get('reused_from') else directory
        route=source/'pair/demand/traffic.rou.xml';digest=sha(route)
        assert digest==complete['route_sha256']
        if digest not in cache:
            counts={key:collections.Counter() for key in ('approach','turn','vehicle_type')}
            vehicles=ET.parse(route).getroot().findall('vehicle')
            for vehicle in vehicles:
                params={p.get('key'):p.get('value') for p in vehicle.findall('param')}
                for key in ('approach','turn'):counts[key][params[key]]+=1
                counts['vehicle_type'][vehicle.get('type')]+=1
            cache[digest]=dict(generated=len(vehicles),counts={k:dict(v) for k,v in counts.items()},
                realized_shares={k:{name:n/len(vehicles) for name,n in values.items()} for k,values in counts.items()})
        key=job['group']+'/'+case_name(job['case'])
        if key not in records:records[key]=dict(case=job['case'],route_sha256=digest,methods=[],**cache[digest])
        assert records[key]['route_sha256']==digest,'Paired methods have different generated demand'
        records[key]['methods'].append(job['method'])
        if job.get('stress'):
            config=yaml.safe_load((source/'pair/controlled_config.yaml').read_text())
            ew={'tidal70':.7,'tidal80':.8,'left50':.5}[job['stress']]
            turns={'L':.5,'S':.35,'R':.15} if job['stress']=='left50' else dict(L=1/3,S=1/3,R=1/3)
            expected={a+'_'+t:(ew/2 if a in 'EW' else (1-ew)/2)*probability for a in 'ESWN' for t,probability in turns.items()}
            assert set(config['movement_probabilities'])==set(expected)
            assert all(math.isclose(config['movement_probabilities'][m],p,rel_tol=0,abs_tol=1e-12) for m,p in expected.items())
            records[key].update(nominal_east_west_share=ew,nominal_turn_shares=turns)
        if job.get('topology')=='Topo-B':assert records[key]['counts']['approach'].get('N',0)==0
    exports={}
    for key,record in records.items():
        group=key.split('/')[0]
        if not group.startswith('stress_'):continue
        category=group.removeprefix('stress_');case=case_name(record['case'])
        source=OUT/'frozen_routes'/category/case
        destination=OUT/'frozen_routes_stress'/category/case
        frozen=json.loads((source/'manifest.json').read_text());proof={}
        for name,digest in frozen['sha256'].items():
            original=source/'demand'/name;target=destination/'demand'/name
            assert sha(original)==digest
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copyfile(original,target)
            assert sha(target)==digest;proof[name]=digest
        exported=dict(case=record['case'],source_directory=str(source.relative_to(ROOT)),
            source_manifest_sha256=sha(source/'manifest.json'),sha256=proof,
            generated_population=record['generated'],purpose='Byte-identical review export of the frozen routes actually used by every paired method.')
        write(destination/'manifest.json',exported)
        exports[key]=dict(path=str(destination.relative_to(ROOT)),manifest_sha256=sha(destination/'manifest.json'))
    assert len(exports)==30
    write(EVIDENCE/'route_pairing_and_demand_audit.json',dict(passed=True,complete=True,
        registered_comparisons=len(jobs),route_case_groups=len(records),unique_route_byte_sequences=len(cache),
        frozen_stress_route_exports=exports,
        identical_routes_within_each_method_comparison=True,stress_nominal_probabilities_verified=True,
        realized_share_definition='Finite-sample route counts; no forcing or selection to match the nominal probability exactly.',
        records=records,source_sha256=sha(__file__)))

if __name__=='__main__':main()
