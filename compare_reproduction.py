#!/usr/bin/env python3
"""Check every paired vehicle against the untouched v348 historical evidence."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-12)
    return a == b


def main():
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    a = p.parse_args()
    new = (ROOT/a.output).resolve()
    old = ROOT/'evidence/v348_original'
    report = json.loads((new/'paired_matrix_report.json').read_text())
    historical = json.loads((old/'paired_matrix_report.json').read_text())
    ref = {(x['pair_contract']['target_icv_penetration'], x['pair_contract']['seed']):x
           for x in historical['comparisons']}
    results = []
    for pair in report['comparisons']:
        penetration, seed = pair['pair_contract']['target_icv_penetration'], pair['pair_contract']['seed']
        relative = Path(f'penetration_{round(penetration*100):03d}/seed_{seed}')
        def vehicles(path):
            return {x['vehicle_id']: x for x in csv.DictReader(path.open())}
        x, y = vehicles(new/relative/'paired_vehicle_deltas.csv'), vehicles(old/relative/'paired_vehicle_deltas.csv')
        vehicle_equal = x == y
        fields = ['paired_delta', 'safety_delta', 'efficiency_delta', 'supervision_gates', 'controlled_runtime_audit']
        field_equal = {key:same(pair.get(key),ref[penetration,seed].get(key)) for key in fields}
        results.append(dict(scene=str(relative),paired_vehicles=len(x),vehicle_csv_exact=vehicle_equal,
                            checks=field_equal,passed=vehicle_equal and all(field_equal.values())))
    result = dict(pair_count=report['pair_count'],expected_pair_count=report['expected_pair_count'],
                  complete=report['pair_count_complete'],scenes=results,
                  passed=report['pair_count_complete'] and all(x['passed'] for x in results),
                  note='Reproducing the historical result does not mean formal tail/safety deployment approval.')
    (new/'historical_reproduction_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
