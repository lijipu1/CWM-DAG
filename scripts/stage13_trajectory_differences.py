"""Disclose every archived trajectory difference; never edit observations."""
from pathlib import Path
import sys,collections,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *
from scripts.stage13_measurements import read_rows

def main():
    environment();memory_gate();master=json.loads((SOURCE/'stage12_evidence/trc_stage12_master_results.json').read_text());reports=[];observed=0
    for path in (OUT/'canonical').glob('*/*/metrics.json'):
        if not path.with_name('complete.json').exists():continue
        observed+=1
        m=json.loads(path.read_text())
        if m['stage12_equivalence']['trajectory_bytes_exact']:continue
        old=next(r for r in master['scenarios'][m['method']] if r['case']==m['case'])
        a=read_rows(path.parent/'pair/controlled/vehicle_trajectory.csv');b=read_rows(Path(old['source'])/'vehicle_trajectory.csv')
        key=lambda r:(r['simulation_time'],r['vehicle_id'])
        aa={key(r):r for r in a};bb={key(r):r for r in b};counts=collections.Counter();maximum={};examples=[]
        assert len(aa)==len(a) and len(bb)==len(b)
        for k in aa.keys()&bb.keys():
            for field in aa[k]:
                if aa[k][field]==bb[k][field]:continue
                counts[field]+=1
                try:delta=abs(float(aa[k][field])-float(bb[k][field]));maximum[field]=max(maximum.get(field,0),delta)
                except ValueError:pass
                if len(examples)<8:examples.append(dict(time=k[0],vehicle=k[1],field=field,stage13=aa[k][field],stage12=bb[k][field]))
        reports.append(dict(case=m['case'],method=m['method'],stage13_metrics_sha256=sha(path),
            row_identity_equal=aa.keys()==bb.keys(),field_difference_counts=dict(counts),maximum_absolute_numeric_difference=maximum,
            examples=examples,required_outcomes_exact=all(m['stage12_equivalence'][k] for k in ('vehicle_outcomes_exact','total_collisions_exact','icv_collisions_exact','any3_exact'))))
    write(EVIDENCE/'canonical_trajectory_differences.json',dict(complete=observed==552,canonical_episodes_checked=observed,episodes=reports,
        scope='All currently completed canonical episodes with unequal trajectory file bytes. Full raw files retained unchanged. Not a trajectory-equivalence claim.',
        numerical_tolerance_used_for_outcome_acceptance=False,source_sha256=sha(__file__)))
    print('Trajectory differences disclosed:',len(reports))

if __name__=='__main__':main()
