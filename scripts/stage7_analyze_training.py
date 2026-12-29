"""Read-only training reports, preserving scoring and full-population views."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage2_report import rows,differences,summarize
from scripts.stage7_tail_diagnosis import write
from scripts.tail_causal_tracer import chains_for_pair
from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate

def analyze(root):
    root=Path(root).resolve()
    assert root.is_relative_to(ROOT/'outputs')
    result=[];pool=[]
    for path in sorted(root.glob('*/*/metrics.json')):
        pair=path.parent/'pair';m=json.loads(path.read_text())
        comparison=json.loads((pair/'paired_comparison.json').read_text())
        seed=comparison['pair_contract'].get('seed')
        if seed is None:
            seed=int(path.parent.parent.name.rsplit('_s',1)[1])
        assert seed in {*range(1001,1009),17,21,29,37,53}
        candidate=rows(pair/'controlled/vehicle_summary.csv')
        native=rows(pair/'native_baseline/vehicle_summary.csv')
        full=differences(candidate,native);pool.extend(full)
        m.update(case=path.parent.parent.name,all_vehicle_native_deltas=summarize(full),
            full_population_count=len(candidate),full_population_completed=sum(
                r['completed'].lower()=='true' for r in candidate.values()),
            failed_safety=[k for k,v in m['safety_gates'].items() if not v],
            failed_supervision=[k for k,v in m['all_original_gates'].items() if not v],
            failed_stage=[k for k,v in m['stage_acceptance_checks'].items() if not v])
        base=ROOT/'outputs/stage6_paired_v1/train'/m['case']/'G0_Statutory/pair'
        if base.exists():
            assert (pair/'native_baseline/vehicle_summary.csv').read_bytes()==(base/'native_baseline/vehicle_summary.csv').read_bytes()
            m['rolling']=paired_rolling_rate(json.loads((base/'controlled/runtime/passby_passages.json').read_text()),
                json.loads((pair/'controlled/runtime/passby_passages.json').read_text()))
        cards=chains_for_pair(pair,100000)
        m['causal_cards']=[{k:v for k,v in c.items() if k not in ('_ids','pair')} for c in cards]
        result.append(m)
        print(json.dumps({k:m[k] for k in ('case','failed_safety','failed_supervision','failed_stage','all_vehicle_native_deltas')},ensure_ascii=False))
    summary=dict(training_only=True,cases=len(result),metrics=result,
        all_vehicle_native_deltas=summarize(pool),
        six_safety_pass_cases=sum(not r['failed_safety'] for r in result),
        strict_supervision_pass_cases=sum(not r['failed_supervision'] for r in result),
        stage_acceptance_pass_cases=sum(r['stage_acceptance'] for r in result))
    write(root/'full_population_analysis.json',summary)
    return summary

if __name__=='__main__': analyze(sys.argv[1])
