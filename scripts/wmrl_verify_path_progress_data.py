#!/usr/bin/env python3
"""Check production path memory against all 72 previously verified teacher traces."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from src.wmrl import path_progress as P
from scripts.wmrl_audit_internal_progress import recover_progress
from scripts.wmrl_atomic_json import write
from scripts.wmrl_audit_reward_training_fit import sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--measurements',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    source=json.loads(a.measurements.read_text());entries=source['results']
    if source['status']!='complete' or len(entries)!=72:raise ValueError('Complete 72-scene reference required')
    files=[Path(__file__),a.measurements,ROOT/'src/wmrl/path_progress.py',ROOT/'scripts/wmrl_audit_internal_progress.py']
    hashes={str(p):sha(p) for p in files}
    report=dict(status='running',scope=__doc__,source_sha256=hashes,results=[],model_updated=False,formal_acceptance_evaluated=False)
    write(a.output,report)
    for entry in entries:
        pair=Path(entry['pair']);path=pair/'controlled/runtime/rl_transitions.npz'
        if sha(path)!=entry['input_sha256']['controlled/runtime/rl_transitions.npz']:raise ValueError('Teacher changed')
        with np.load(path) as z:raw=z['tokens'];mask=z['mask'];ids=z['vid']
        positions,known=recover_progress(raw,mask,ids)
        result=P.trajectory(raw,mask,ids)
        np.testing.assert_array_equal(result[...,0],(positions/100).astype(np.float32))
        np.testing.assert_array_equal(result[...,1],known)
        cut=len(raw)//2
        np.testing.assert_array_equal(P.trajectory(raw[:cut],mask[:cut],ids[:cut]),result[:cut])
        report['results'].append(dict(pair=str(pair),input_sha256=sha(path),contexts=int(mask.sum()),
            inside_contexts=int(((raw[...,18]>.5)&mask).sum()),production_memory_byte_equal=True,prefix_causal=True))
        if len(report['results'])%12==0:
            write(a.output,report);print(json.dumps(dict(completed=len(report['results']))),flush=True)
    if any(sha(p)!=h for p,h in hashes.items()):raise ValueError('Source changed')
    report.update(status='complete',teachers=72,contexts=sum(r['contexts'] for r in report['results']),
        inside_contexts=sum(r['inside_contexts'] for r in report['results']))
    write(a.output,report)


if __name__=='__main__':main()
