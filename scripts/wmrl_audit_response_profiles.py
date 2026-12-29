#!/usr/bin/env python3
"""Read actual scenario configuration and observed vehicle types behind every fork.

Directory labels are never treated as configuration evidence. This is a metadata
audit only and does not alter trajectories, losses, or any qualification result.
"""
from pathlib import Path
import argparse, hashlib, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml
from scripts.wmrl_atomic_json import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--responses', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    pairs = set(); hashes = {}
    for root in args.responses:
        p = root/'protocol.json'; data = p.read_bytes(); protocol = json.loads(data)
        hashes[str(p)] = hashlib.sha256(data).hexdigest()
        pairs.update(Path(job['pair']) for job in protocol['jobs'])
    rows = []
    for pair in sorted(pairs):
        paths = [pair/'controlled_config.yaml', pair/'demand/traffic_generation_summary.json',
                 pair/'controlled/runtime/rl_transitions.npz']
        payloads = [p.read_bytes() for p in paths]
        config = yaml.safe_load(payloads[0]); demand = json.loads(payloads[1])
        if float(config['icv_penetration']) != float(demand['icv_penetration_target']):
            raise ValueError('Configured and generated penetration differ: '+str(pair))
        with np.load(paths[2]) as z:
            x, ids, mask = z['tokens'], z['vid'], z['mask'] > 0
            icv = np.unique(ids[mask & ((x[..., 12]+x[..., 13]) > .5)])
            hdv = np.unique(ids[mask & (x[..., 14] > .5)])
            all_ids = np.unique(ids[mask])
        if np.intersect1d(icv, hdv).size or len(icv)+len(hdv) != len(all_ids) or np.any(all_ids < 0):
            raise ValueError('Unaccounted or changing observed vehicle type')
        if (len(icv), len(hdv)) != (demand['icv_count'], demand['hdv_count']):
            raise ValueError('Incomplete observed demand population: '+str(pair))
        rows.append(dict(pair=str(pair), target_flow=config['target_vehicles_per_hour'],
            configured_penetration=config['icv_penetration'], actual_penetration=demand['actual_icv_penetration'],
            observed_icvs=len(icv), observed_hdvs=len(hdv)))
        hashes.update({str(p): hashlib.sha256(data).hexdigest() for p, data in zip(paths, payloads)})
    write(args.output, dict(scope='Actual configurations, generated demand and all observed identities; directory labels not used as values',
        unique_pairs=len(rows), sources_sha256=hashes, rows=rows, model_updated=False, formal_acceptance_evaluated=False,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for flow, pen in sorted({(r['target_flow'], r['configured_penetration']) for r in rows}):
        part = [r for r in rows if (r['target_flow'], r['configured_penetration']) == (flow, pen)]
        print(json.dumps(dict(flow=flow, configured_penetration=pen, pairs=len(part),
            observed_icvs=sum(r['observed_icvs'] for r in part), observed_hdvs=sum(r['observed_hdvs'] for r in part))), flush=True)


if __name__ == '__main__':
    main()
