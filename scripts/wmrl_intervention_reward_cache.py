"""Validate complete intervention reward caches before mixing training domains."""
from pathlib import Path
import hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TRAIN=set(range(1001,1025))|set(range(1049,1061))
HELD={1006,1012,1018,1024,1054,1060}


def validate_population(data,protocol):
    seeds=set(np.asarray(data['seed']).tolist())
    if not seeds or not seeds<=TRAIN-HELD or seeds!=set(protocol['seeds']):
        raise ValueError('Intervention cache contains held/development seeds or differs from its manifest')
    if len(data['weight'])!=protocol['rows'] or np.any(data['selection_weight']) or np.any(data['audit_weight']):
        raise ValueError('Intervention fitting cache population/evaluation weights changed')
    if any(len(v)!=protocol['rows'] or not np.isfinite(v).all() for v in data.values()):
        raise ValueError('Invalid intervention cache arrays')
    if np.any(data['weight']<=0):raise ValueError('Every cached fitting row needs positive inclusion weight')


def load_verified(path):
    path=Path(path);protocol=json.loads((path/'protocol.json').read_text())
    if (protocol['kind']!='verified_full_intervention_reward_cache_v1' or
        not protocol['all_fitting_cases_retained'] or protocol['outcome_filtering'] or
        protocol['formal_acceptance_evaluated']):raise ValueError('Invalid complete-intervention training contract')
    if hashlib.sha256((path/'train_cache.npz').read_bytes()).hexdigest()!=protocol['cache_sha256']:
        raise ValueError('Intervention cache bytes changed')
    for name,digest in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Intervention extraction source changed')
    for name,digest in protocol['input_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('Intervention source replay changed')
    with np.load(path/'train_cache.npz') as z:data={k:z[k] for k in z.files}
    validate_population(data,protocol)
    return data,dict(protocol_sha256=hashlib.sha256((path/'protocol.json').read_bytes()).hexdigest(),
        cases=protocol['cases'],rows=protocol['rows'],seeds=protocol['seeds'],cache_sha256=protocol['cache_sha256'])
