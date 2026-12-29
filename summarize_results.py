#!/usr/bin/env python3
"""Print completion and raw per-vehicle regression metrics without changing gates."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    args = p.parse_args()
    report = json.loads((args.output / 'paired_matrix_report.json').read_text())
    print(f"配对完成：{report['pair_count']}/{report['expected_pair_count']}，完整={report['pair_count_complete']}")
    print(f"矩阵正式验收：{report['aggregate']['formal_acceptance_passed']}")
    print('渗透率,seed,ICV平均等待改善(s),ICV平均loss改善(s),最大等待回退(s),最大loss回退(s),超原始门槛车辆数')
    rows = []
    for pair in sorted(args.output.glob('penetration_*/seed_*')):
        delta = pair / 'paired_vehicle_deltas.csv'
        if not delta.exists():
            continue
        vehicles = [r for r in csv.DictReader(delta.open()) if r['vehicle_type'] == 'ICV']
        if not vehicles:
            continue
        wait = [float(v['waiting_time_delta']) for v in vehicles]
        loss = [float(v['time_loss_delta']) for v in vehicles]
        row = [pair.parent.name, pair.name, -sum(wait)/len(wait), -sum(loss)/len(loss),
               max(wait), max(loss), sum(w > 2.000000001 or l > 6.500000001 for w, l in zip(wait, loss))]
        rows.append(row)
        print(','.join(f'{x:.6f}' if isinstance(x, float) else str(x) for x in row))
    with (args.output / 'portable_summary.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['penetration', 'seed', 'mean_wait_improvement', 'mean_loss_improvement',
                    'max_wait_regression', 'max_loss_regression', 'raw_threshold_failure_vehicle_count'])
        w.writerows(rows)
    return 0 if report['pair_count_complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
