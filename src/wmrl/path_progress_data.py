"""Recover missing causal path memory for verified, immutable replay windows.

Read the original full observed prefix. A cached 32-frame window alone cannot
establish the absolute position of an entity already inside at its first frame.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np
from src.wmrl import path_progress as P


@lru_cache(maxsize=8)
def manifest(root):
    rows=json.loads((Path(root)/'manifest.json').read_text())
    result={row['path']:row for row in rows}
    if len(result)!=len(rows):raise ValueError('Duplicate intervention-window paths')
    return result


def supplement(path,window):
    """Return only the added memory; original arrays/labels stay byte-identical."""
    path=Path(path);record=manifest(str(path.parent))[path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
        raise ValueError('Original intervention window bytes changed')
    runtime=Path(record['source'])/'controlled/runtime/rl_transitions.npz'
    start=record['start'];length=len(window['x']);end=start+length
    history=len(window['history_x']);begin=max(0,start-history)
    with np.load(runtime) as z:
        raw=z['tokens'][:end];mask=z['mask'][:end];vid=z['vid'][:end]
        time=z['time'][:end]
    if len(raw)!=end or not np.allclose(np.diff(time),.4,atol=1e-4,rtol=0):
        raise ValueError('Missing complete observed prefix or wrong decision clock')
    for name,value in [('x',raw),('mask',mask),('vid',vid)]:
        if not np.array_equal(window[name],value[start:end]):
            raise ValueError('Window differs from its recorded source: '+name)
        pad=np.full((history-(start-begin),*value.shape[1:]),-1 if name=='vid' else 0,dtype=value.dtype)
        expected=np.concatenate([pad,value[begin:start]])
        if not np.array_equal(window['history_'+name],expected):
            raise ValueError('History differs from its recorded source: '+name)
    progress=P.trajectory(raw,mask,vid,.4)
    pad=np.zeros((history-(start-begin),*progress.shape[1:]),np.float32)
    return dict(progress=progress[start:end],history_progress=np.concatenate([pad,progress[begin:start]]))
