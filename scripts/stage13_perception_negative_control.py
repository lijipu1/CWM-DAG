"""Confirm observation perturbations never alter uncontrolled SUMO physics."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *
from scripts.stage13_protocol import LEVELS

def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args();environment();memory_gate()
    reports=[];missing=[]
    for q,p in ((1200,.4),(1600,.6),(2000,.8)):
        for seed in range(601,606):
            case=case_name((q,p,seed));baseline=OUT/'robust_L0_Ideal'/case/'NonCoop-Rule'
            for level in LEVELS:
                d=OUT/('robust_'+level)/case/'NonCoop-Rule'
                if not all((x/'complete.json').exists() for x in (baseline,d)):missing.append([case,level]);continue
                ref=json.loads((baseline/'metrics.json').read_text());m=json.loads((d/'metrics.json').read_text())
                assert m['source_sha256']['vehicle_trajectory.csv']==ref['source_sha256']['vehicle_trajectory.csv']
                assert m['source_sha256']['vehicle_summary.csv']==ref['source_sha256']['vehicle_summary.csv']
                for key in ('total_collisions','icv_collisions','any3_conflicts','harsh_brakes_lt_3_0','total_fuel_mg'):
                    assert m[key]==ref[key],(case,level,key)
                reports.append(dict(case=case,level=level,metrics_sha256=sha(d/'metrics.json'),trajectory_equal=True,vehicle_summary_equal=True))
    result=dict(passed=not missing or a.partial,complete=not missing,expected_episodes=60,verified_episodes=len(reports),
        missing=missing,episodes=reports,scope='NonCoop-Rule has no external observation-dependent controller. All severity levels must retain identical ground-truth physics at the matched 0.1 s step.',source_sha256=sha(__file__))
    write(EVIDENCE/'perception_negative_control.json',result);assert result['passed'];print('Negative controls verified:',len(reports))

if __name__=='__main__':main()
