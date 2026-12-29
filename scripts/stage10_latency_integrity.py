"""Verify profiling is an observation-only repeat of each frozen official case."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    base=ROOT/'outputs/stage10_trc_benchmark';rows=[]
    for method in ('FCFS-AIM','VP-DFST','A5_CPDAG_NRCE_LLM6','Ours'):
        for flow in (800,1200,1400):
            case=f'f{flow}_p0.6_s42';profile=base/'latency_profile'/case/method;official=base/case/method
            assert (profile/'complete.json').exists(),(method,flow,'unfinished profile')
            pairs={name:dict(profile=sha(profile/'pair/controlled'/name),official=sha(official/'pair/controlled'/name)) for name in ('vehicle_summary.csv','vehicle_trajectory.csv')}
            assert all(v['profile']==v['official'] for v in pairs.values()),(method,flow,'profile changed behavior')
            audit=json.loads((profile/'complete.json').read_text())
            assert audit['collision_check_junctions'] and audit['vehicle_manifest_identity']['passed']
            assert audit['route_sha256']==json.loads((official/'complete.json').read_text())['route_sha256']
            rows.append(dict(method=method,case=[flow,.6,42],files=pairs,route_sha256=audit['route_sha256'],latency_sha256=sha(profile/'latency.json')))
    (ROOT/'stage10_evidence/latency_integrity.json').write_text(json.dumps(dict(passed=True,verified_profile_episodes=len(rows),rows=rows),indent=2)+'\n')
    print('All 12 profile episodes match frozen official vehicle summaries and trajectories byte-for-byte.')
if __name__=='__main__':main()
