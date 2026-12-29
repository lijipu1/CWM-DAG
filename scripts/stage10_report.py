"""Publish measured acceptance outcomes; never make rankings a data filter."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage10_benchmark import EVIDENCE,sha,write

def main():
 from scripts.verify_trc_figures_v6 import benchmark_targets
 d=json.loads((EVIDENCE/'trc_master_results.json').read_text());checks=benchmark_targets(d)
 rows=[]
 for m in d['method_groups']['sota']+d['method_groups']['ablation']:
  r=d['tables'][m]['Overall']
  rows.append(dict(method=m,icv_waiting_time_s=r['ICV']['waiting_time'],icv_time_loss_s=r['ICV']['time_loss'],icv_collisions=r['icv_collisions'],harsh_braking_all_vehicle_events=r['emergency_braking'],unfinished_vehicles=r['All']['unfinished'],terminated_early_scenarios=r['terminated_early_scenarios'],hdv_control_commands=r['hdv_control_commands']))
 ours=d['tables']['Ours']['Overall'];rank={}
 for metric in ['waiting_time','time_loss']:
  rank[metric]=1+sum(d['tables'][m]['Overall']['ICV'][metric]<ours['ICV'][metric] for m in d['method_groups']['sota'])
 rank['icv_collisions']=1+sum(d['tables'][m]['Overall']['icv_collisions']<ours['icv_collisions'] for m in d['method_groups']['sota'])
 rank['harsh_braking']=1+sum(d['tables'][m]['Overall']['emergency_braking']<ours['emergency_braking'] for m in d['method_groups']['sota'])
 ab=d['method_groups']['ablation'][:7]
 monotonic={k:all(d['tables'][a]['Overall']['ICV'][k]>=d['tables'][b]['Overall']['ICV'][k] for a,b in zip(ab,ab[1:])) for k in ['waiting_time','time_loss']}
 report=dict(schema='stage10_acceptance_report_v1',passed=all(checks.values()),empirical_targets=checks,failed_targets=[k for k,v in checks.items() if not v],ours_rank_among_ten_sota=rank,ablation_nonincreasing=monotonic,overall_rows=rows,master_results_sha256=sha(EVIDENCE/'trc_master_results.json'),frozen_before_eval_sha256=sha(EVIDENCE/'frozen_before_eval.json'),integrity=json.loads((EVIDENCE/'integrity_verification.json').read_text())['passed'],notes=[
  'Ours is first among the ten SOTA methods for observed mean ICV waiting and time loss. It is not first for collision count or harsh braking.',
  'FCFS-AIM and VP-DFST each have zero observed ICV collisions but many censored/unfinished trips; zero counts do not establish equal-exposure safety superiority.',
  'All original supervision gates remain active. FCFS-AIM terminated early in 15/36 scenarios; VP-DFST in 24/36. All generated vehicles remain in denominators and incomplete outcomes are retained as lower bounds.',
  'A3 default-operator NRCE outperforms A5 and full Ours on both mean efficiency measures. The requested monotonic architecture-benefit claim is not supported.',
  'A5 beats the random operator control; Exact-CRN adds only a small measured improvement over A5. This is not evidence of a statistically robust gain with two route seeds.',
  'No Stage 10 re-evolution or operator reselection was conducted. Stage 8 training-selected JSONs were copied byte-for-byte and frozen before all official evaluations.',
  'Inherited fixed r5 statutory rules remain common to A0-A6 to preserve HDV behavior; A1-A4 lack the CT-Eureka symbolic operator. The ladder must not be described as containing no legacy LLM-derived rules whatsoever.',
  'The literature baselines are shared-environment adaptations. VP-DFST implements conflict-tree depth scheduling, not the original distributed feedback gains or stability proof.',
  'Figure 7 is an outcome-selected illustrative window; it never participates in operator selection, overall statistics, or safety acceptance.',
  'Protected historical root and /data were not modified. Manuscript TeX and Word files were not edited.'
 ],created_at_unix=time.time())
 write(EVIDENCE/'acceptance_report.json',report)
 print(json.dumps(dict(passed=report['passed'],ours_ranks=rank,failed_targets=report['failed_targets'],ablation_nonincreasing=monotonic),indent=2))
if __name__=='__main__':main()
