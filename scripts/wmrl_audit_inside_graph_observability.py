#!/usr/bin/env python3
"""Count lost same-path ordering in the complete recorded response population.

Inside distance is censored to zero by the actual observation contract. Count
real same-path internal pairs for which the original following graph therefore
has no ordering signal. This diagnoses available information, not a causal
claim about model error; all cases and all original objectives remain intact.
"""
from pathlib import Path
import argparse,gc,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import action_response as R,graph as G
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    protocol=json.loads(a.protocol.read_text())
    files=[Path(__file__),a.protocol,ROOT/'scripts/wmrl_atomic_json.py',ROOT/'scripts/wmrl_audit_reward_training_fit.py',*sorted((ROOT/'src/wmrl').glob('*.py'))]
    hashes={str(p.resolve()):sha(p) for p in files}
    result=dict(status='running',scope=__doc__,source_sha256=hashes,domains={},
        unit='All fitting/held intervention case exposures; repeated vehicles and origins are not independent trials',
        uses_model_predictions=False,model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,result)
    held=set(protocol['response_held_training_seeds']);cases=0
    for path in protocol['sources']['responses']+protocol['sources']['additional_training_responses']:
        rows,manifest=R.load(path,'train')
        if manifest!=protocol['response_manifest'][path]:raise ValueError('Original manifest changed')
        groups={label:dict(cases=0,live=0,inside=0,same_path_inside=0,unrepresented_directed_pairs=0,
            unexpected_nonzero_inside_distance=0,speed_effect_sse=0.,inside_speed_effect_sse=0.,same_path_speed_effect_sse=0.) for label in ('fitting','intervention_held')}
        for row in rows:
            name='intervention_held' if row['metadata']['seed'] in held else 'fitting';out=groups[name]
            x=row['target_x'][1:21];alive=row['target_alive'][1:21]*row['prefix_mask'][-1]
            lane=np.broadcast_to(row['prefix_lane'][-1],alive.shape)
            inside=(x[...,18]>.5)*(alive>0);same=(lane[..., :,None]==lane[...,None,:])&(lane[..., :,None]>=0)
            pair=same*inside[..., :,None]*inside[...,None,:]*(1-np.eye(alive.shape[-1]))
            # Directly evaluate the original complete graph, not a proxy formula.
            coop,stat,follow,_,_=G.relations(x,alive,row['target_ctrl'][1:21],np,lane,lane_geometry=True,noncooperative_obstacles=True)
            if np.any((pair>0)&((coop+stat+follow)>0)):raise ValueError('Same-path inside pair unexpectedly represented; inspect before interpreting')
            affected=(pair.sum(-1)>0);common=alive[:,0]*alive[:,1]
            delta=(x[:,1,:,16]-x[:,0,:,16])*14;squared=delta.astype(np.float64)**2*common
            out['cases']+=1;out['live']+=int(alive.sum());out['inside']+=int(inside.sum())
            out['same_path_inside']+=int(affected.sum());out['unrepresented_directed_pairs']+=int(pair.sum())
            out['unexpected_nonzero_inside_distance']+=int(((np.abs(x[...,15])>1e-7)*inside).sum())
            out['speed_effect_sse']+=float(squared.sum())
            out['inside_speed_effect_sse']+=float((squared*(inside[:,0]|inside[:,1])).sum())
            out['same_path_speed_effect_sse']+=float((squared*(affected[:,0]|affected[:,1])).sum())
        for out in groups.values():
            out['same_path_fraction_of_live']=out['same_path_inside']/max(out['live'],1)
            out['same_path_fraction_of_inside']=out['same_path_inside']/max(out['inside'],1)
            out['inside_fraction_of_true_speed_effect_sse']=out['inside_speed_effect_sse']/max(out['speed_effect_sse'],1e-30)
            out['same_path_fraction_of_true_speed_effect_sse']=out['same_path_speed_effect_sse']/max(out['speed_effect_sse'],1e-30)
        result['domains'][path]=groups;cases+=len(rows);write(a.output,result)
        print(json.dumps(dict(domain=path,groups=groups)),flush=True);del rows;gc.collect()
    if cases!=4968:raise ValueError('Incomplete original response population')
    if any(sha(path)!=h for path,h in hashes.items()):raise ValueError('Frozen input changed')
    result.update(status='complete',cases=cases);write(a.output,result)


if __name__=='__main__':main()
