#!/usr/bin/env python3
"""Describe fixed loss normalization; do not infer gradient dominance or change weights."""
from pathlib import Path
import argparse,hashlib,json,pickle
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','model','reference-probe','code','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    protocol=load(a.protocol);proof=load(a.reference_probe);wm=pickle.loads(a.model.read_bytes())
    if protocol['parent_sha256']!=sha(a.model) or proof['source_sha256'].get(str(a.model.resolve()))!=sha(a.model):raise ValueError('Different original parent')
    if protocol['inside_path_common_weight']!=1 or protocol['path_position_weight']!=1 or protocol['absolute_motion_weight']!=1:raise ValueError('Expected original complete loss units')
    source=a.code/'src/wmrl/action_response.py'
    if protocol['code_sha256'].get('src/wmrl/action_response.py')!=sha(source):raise ValueError('Training source changed')
    scale=np.asarray(protocol['inside_path_effect_statistics']['scale'],np.float64)
    absolute=float(wm['scale'][15]);ratio=(absolute/scale)**2
    if scale.shape!=(20,) or protocol['inside_path_effect_statistics']['cases']!=4144:raise ValueError('Complete fitting-only scale required')
    if proof['status']!='complete' or len(proof['batches'])!=8:raise ValueError('Original complete gradient probe required')
    values=[]
    for row in proof['batches']:
        m=row['before'];rest=m['physical']+m['control']+.2*m['survival']+5*m['effect']+m['control_effect']+m['motion_effect']+m['absolute_motion']+m['inside_path_position']+m['inside_path_effect']+m['phase_proposal_excess']
        values.append(dict(batch=row['batch'],common=m['inside_path_common'],all_other_response_terms=rest,
            common_fraction_of_response_loss=m['inside_path_common']/(m['inside_path_common']+rest)))
    files=[Path(__file__).resolve(),a.protocol,a.model,a.reference_probe,source]
    report=dict(status='complete',scope=__doc__,source_sha256={str(p.resolve()):sha(p) for p in files},
        fitting_cases=4144,absolute_distance_scale_m=absolute*100,path_effect_scale_m=(scale*100).tolist(),
        common_vs_absolute_squared_normalization_coefficient=ratio.tolist(),
        coefficient_range=[float(ratio.min()),float(ratio.max())],
        algebra='With identical population weights, ((e1-e0)/s)^2+((e1+e0)/s)^2=2*(e0^2+e1^2)/s^2. This identity concerns the added inside terms; all original losses remain.',
        scope_limits='Coefficient ratio alone ignores branch factors, population weights, fixed gates and clipping. Loss size is not gradient size. Deleted-position components may have zero gradient; no causality or generalization claim.',
        fixed_eight_batch_loss_values=values,model_updated=False,weight_changed=False,joint_qualified=False)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(a.output),coefficient_range=report['coefficient_range'],mean_common_loss_fraction=float(np.mean([v['common_fraction_of_response_loss'] for v in values])))))


if __name__=='__main__':main()
