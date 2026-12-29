"""Check high-flow left-turn outcomes without hiding any generated vehicles."""
from pathlib import Path
from collections import defaultdict
import csv,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write,case_name


def main():
    protect_worker();wait_for_memory()
    import numpy as np
    frozen=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
    records=[];sources={}
    for q in (2400,2600,2800,3000):
        for seed in (42,73):
            case=(q,1.,seed)
            for method in ('Signal-Control','Max-Pressure','CWM-DAG'):
                directory=OUT/'scan'/case_name(case)/method
                completion=directory/'complete.json';summary=directory/'pair/controlled/vehicle_summary.csv'
                result=json.loads(completion.read_text())
                assert result['controller_sha256']==frozen['controller_sha256']
                with summary.open() as stream:rows=list(csv.DictReader(stream))
                assert len(rows)==result['generated_population']
                assert len({row['vehicle_id'] for row in rows})==len(rows)
                assert all(row['vehicle_type']=='ICV' for row in rows)
                groups=defaultdict(list)
                for row in rows:groups[row['movement_id']].append(row)
                movements={}
                for movement,selected in sorted(groups.items()):
                    item=dict(n=len(selected),completed=sum(r['completed']=='True' for r in selected))
                    for key in ('waiting_time','time_loss'):
                        values=[float(r[key] or 0) for r in selected]
                        item[key]=dict(mean=float(np.mean(values)),p95=float(np.quantile(values,.95)),maximum=max(values))
                    movements[movement]=item
                records.append(dict(case=case,method=method,generated_population=len(rows),
                    completed=result['completed'],icv_collisions=result['icv_collisions'],movements=movements))
                for path in (completion,summary):sources[str(path.relative_to(ROOT))]=sha(path)
    payload=dict(controller_sha256=frozen['controller_sha256'],analysis_sha256=sha(__file__),
        source_sha256=sources,records=records,
        definition='Movement groups contain every generated vehicle. Unfinished delays remain observed lower bounds. No vehicle identities enter selection or aggregation.')
    write(EVIDENCE/'high_flow_movement_audit.json',payload)
    lines=['# High-flow movement audit','',
        'Full-penetration cases; all generated vehicles retained. Mean time loss and maximum left-turn waiting are shown in seconds.','',
        '| Demand | Seed | Method | N_L mean time loss | S_L mean time loss | Maximum left-turn waiting | Completed / generated | ICV collisions |',
        '|---:|---:|---|---:|---:|---:|---:|---:|']
    for record in records:
        movements=record['movements'];q,_,seed=record['case']
        maximum=max(row['waiting_time']['maximum'] for name,row in movements.items() if name.endswith('_L'))
        lines.append(f'| {q} | {seed} | {record["method"]} | {movements["N_L"]["time_loss"]["mean"]:.3f} | {movements["S_L"]["time_loss"]["mean"]:.3f} | {maximum:.3f} | {record["completed"]} / {record["generated_population"]} | {record["icv_collisions"]} |')
    (EVIDENCE/'high_flow_movement_audit.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(cases=len(records),all_complete=all(r['completed']==r['generated_population'] for r in records))))


if __name__=='__main__':main()
