#!/usr/bin/env python3
"""Recover only JSON summary writing after all eight immutable gradient batches.

Preserve the failed process, original report and log. Verify every source hash
and completed batch against the original complete probe before summarizing.
No model evaluation, parameter update, data filtering or tolerance changes.
"""
from pathlib import Path
import argparse,hashlib,json,math


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('input','log','reference-probe','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load=lambda p:json.loads(Path(p).read_text())
    data=load(a.input);proof=load(a.reference_probe);log=a.log.read_text()
    if data['status']!='probing' or len(data['batches'])!=8 or proof['status']!='complete':raise ValueError('Exactly eight completed batches required')
    if "result['status']='complete';save()" not in log or 'Object of type int64 is not JSON serializable' not in log:
        raise ValueError('Not the recorded post-computation JSON serialization failure')
    for document in (data,proof):
        if any(sha(p)!=h for p,h in document['source_sha256'].items()):raise ValueError('Frozen inputs changed')
    if data['source_sha256'].get(str(a.reference_probe.resolve()))!=sha(a.reference_probe):raise ValueError('Wrong original probe')
    rows=data['batches'];names=['common_position','control','phase_excess','remaining_original']
    for i,row in enumerate(rows):
        if row['batch']!=i or row['cases']!=proof['batches'][i]['cases'] or not row['original_metrics_reproduced']:
            raise ValueError('Changed or incomplete verified batch')
        if set(row['component_gradient_l2'])!=set(names):raise ValueError('Missing full objective group')
        for field in ('component_gradient_l2','loss_components'):
            if any(not math.isfinite(v) for v in row[field].values()):raise ValueError('Nonfinite result')
    mean=lambda values:sum(values)/len(rows)
    summary=dict(batches=8,
        mean_gradient_l2={k:mean([r['component_gradient_l2'][k] for r in rows]) for k in names},
        common_control_negative_cosines=int(sum(r['pairwise_cosine']['common_position']['control']<0 for r in rows)),
        common_remaining_negative_cosines=int(sum(r['pairwise_cosine']['common_position']['remaining_original']<0 for r in rows)),
        control_positive_directional_derivatives={arm:int(sum(r['directional_derivative'][arm]['control']>0 for r in rows)) for arm in ('original','phase_proposal')},
        phase_positive_directional_derivatives={arm:int(sum(r['directional_derivative'][arm]['phase_excess']>0 for r in rows)) for arm in ('original','phase_proposal')},
        max_component_sum_relative_l2=max(r['component_sum_relative_l2'] for r in rows),
        common_to_control_gradient_norm_range=[min(r['component_gradient_l2']['common_position']/r['component_gradient_l2']['control'] for r in rows),max(r['component_gradient_l2']['common_position']/r['component_gradient_l2']['control'] for r in rows)],
        common_to_remaining_gradient_norm_range=[min(r['component_gradient_l2']['common_position']/r['component_gradient_l2']['remaining_original'] for r in rows),max(r['component_gradient_l2']['common_position']/r['component_gradient_l2']['remaining_original'] for r in rows)])
    result=dict(status='complete',scope=__doc__,original_process_exit_code=1,original_report_preserved=str(a.input.resolve()),
        original_failure='Post-eight-batch JSON serialization of NumPy int64; failure handler repeated the same serialization error, leaving the last probing snapshot intact.',
        verified_frozen_files=len(set(data['source_sha256'])|set(proof['source_sha256'])),
        source_sha256={**data['source_sha256'],**proof['source_sha256'],**{str(p.resolve()):sha(p) for p in (Path(__file__),a.input,a.log,a.reference_probe)}},
        summary=summary,batches=rows,model_updated=False,weight_selected=False,joint_qualified=False,
        interpretation=data['interpretation'])
    payload=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if json.loads(payload)['batches']!=rows:raise ValueError('Round-trip changed original batch values')
    a.output.write_text(payload);print(json.dumps(summary,allow_nan=False))


if __name__=='__main__':main()
