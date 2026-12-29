#!/usr/bin/env python3
"""Check exact complete-readout legacy forward/gradient compatibility on CPU."""
from pathlib import Path
import argparse,ast,hashlib,json
from types import SimpleNamespace
import numpy as np


def decoder(source,rate):
    import jax
    import jax.numpy as jnp
    tree=ast.parse(source.read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    dec=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='decode')
    helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='dropout_hidden']
    namespace=dict(jax=jax,jnp=jnp,a=SimpleNamespace(cost_dropout=rate))
    exec(compile(ast.Module(body=[*helpers,dec],type_ignores=[]),str(source),'exec'),namespace)
    return namespace['decode']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','candidate','readout','output'):ap.add_argument('--'+name,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    import jax
    import jax.numpy as jnp
    if any(d.platform!='cpu' for d in jax.devices()):raise RuntimeError('Exact parity is a CPU check')
    with np.load(a.readout) as z:p={k:jnp.asarray(z[k]) for k in z.files if k not in ('mean','scale')}
    x=jnp.asarray(np.random.default_rng(88117).normal(size=(512,p['cost_w0'].shape[0])),dtype=jnp.float32)
    before=decoder(a.baseline,0);disabled=decoder(a.candidate,0);enabled=decoder(a.candidate,.1)
    def evaluate(fn):
        values=jax.jit(lambda params:fn(params,x))(p)
        loss=lambda params:sum(jnp.mean(v*v) for v in fn(params,x))
        gradient=jax.jit(jax.grad(loss))(p)
        return jax.tree.leaves((values,gradient))
    reference=evaluate(before);arrays=0
    for fn in (disabled,enabled):
        after=evaluate(fn)
        if len(reference)!=len(after):raise ValueError('Readout schema changed')
        for old,new in zip(reference,after):
            old,new=np.asarray(old),np.asarray(new)
            if old.dtype!=new.dtype or old.shape!=new.shape or old.tobytes()!=new.tobytes():raise ValueError('Deterministic forward/gradient changed')
        arrays+=len(after)
    key=jax.random.key(88119)
    train=jax.jit(lambda params:enabled(params,x,key))(p);repeat=enabled(p,x,key);original=before(p,x)
    np.testing.assert_array_equal(train[2],original[2])
    assert np.max(np.abs(np.asarray(train[0])-np.asarray(original[0])))>1e-6
    gradients=jax.jit(jax.grad(lambda params:sum(jnp.mean(v*v) for v in enabled(params,x,key))))(p)
    assert all(np.isfinite(v).all() for v in jax.tree.leaves((train,gradients)))
    assert all(np.max(np.abs(v))>0 for v in gradients.values())
    np.testing.assert_allclose(train[0],repeat[0],rtol=1e-5,atol=1e-5)
    report=dict(complete_legacy_forward_and_gradient_byte_equal=True,arrays_checked=arrays,
        deterministic_inference_at_dropout01_byte_equal=True,departure_forward_unchanged=True,
        every_original_parameter_has_finite_nonzero_training_gradient=True,training_only_cost_dropout=.1,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),a.baseline,a.candidate)},
        readout_sha256=hashlib.sha256(a.readout.read_bytes()).hexdigest(),model_fitted=False)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
