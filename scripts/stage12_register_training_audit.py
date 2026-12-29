"""Outcome-independent training curriculum and twelve-tier disjoint audit."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,write,sha,case_name
from scripts.stage12_native import prepare
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    curriculum=[(q,p,2101+4*i+j) for i,q in enumerate((800,1200,1600,2000,2400,2800))
                for j,p in enumerate((.2,.6,.8,1.))]
    audit=[(q,.6 if i%2==0 else .8,3101+i) for i,q in enumerate(range(800,3001,200))]
    for name,payload in [
        ('training_plan.json',dict(curriculum=curriculum,episodes=24,
            design='Fixed four penetration levels at six demand tiers; no official outcomes select curriculum cells.')),
        ('audit_plan.json',dict(calibration=audit,episodes=24,methods=['NonCoop-Rule','CWM-DAG'],
            design='One disjoint seed at each of all twelve 200 veh/h tiers; alternating 60% and 80% penetration retains HDVs while covering 3000 veh/h.',
            fitting_permitted=False,coverage_is_descriptive=True))]:
        path=EVIDENCE/name
        assert not path.exists(),'Registration cannot be overwritten'
        write(path,payload)
    records={}
    for case in curriculum+audit:
        wait_for_memory();records[case_name(case)]=prepare(case)
    write(EVIDENCE/'training_audit_routes_prepared.json',dict(routes=records,
        training_plan_sha256=sha(EVIDENCE/'training_plan.json'),audit_plan_sha256=sha(EVIDENCE/'audit_plan.json')))


if __name__=='__main__':main()
