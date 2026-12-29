"""Select the requested representative benchmark from measured grid boundaries."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_regime import FLOWS,PENS,SEEDS


def domains(regime):
    if not regime.get('complete'):raise ValueError('The full primary grid is required')
    critical=regime['Q_crit'];all_p=[];high=[]
    for q in FLOWS:
        if critical is not None and q<=critical:
            all_p.extend((q,p) for p in PENS)
        else:
            threshold=regime['p_W_star'][str(q)]
            if threshold is not None:high.extend((q,p) for p in PENS if p>=threshold)
    canonical=sorted({q for q in FLOWS if critical is not None and q<=critical and (q-800)%400==0}
                     | ({critical} if critical is not None else set()))
    representative=sorted([(q,p) for q,p in all_p if q in canonical]+high)
    return dict(Q_crit=critical,domain_all_p=all_p,domain_high_demand=high,
        domain=sorted(all_p+high),canonical_all_p_tiers=canonical,
        evaluation=[(q,p,s) for q,p in representative for s in SEEDS],
        evaluation_all_p=[(q,p,s) for q,p in all_p if q in canonical for s in SEEDS],
        evaluation_high_demand=[(q,p,s) for q,p in high for s in SEEDS])


def main():
    from scripts.stage11_resources import protect_worker,wait_for_memory
    from scripts.stage12_benchmark import EVIDENCE,write,sha
    protect_worker();wait_for_memory()
    path=EVIDENCE/'m1_regime_summary.json';regime=json.loads(path.read_text())
    plan=domains(regime)
    assert plan['evaluation'],'No viable benchmark cell is established'
    plan.update(curriculum=json.loads((EVIDENCE/'training_plan.json').read_text())['curriculum'],
        calibration=json.loads((EVIDENCE/'audit_plan.json').read_text())['calibration'],
        latency=[(q,1.,42) for q in (800,1200,1600,2000,2400,2800,3000)],
        m1_regime_sha256=sha(path),
        definition='All-p domain uses the measured contiguous joint-dominance prefix. Above it, every tested tier uses its persistent waiting-dominance penetration threshold against all three baselines.',
        aggregation_scope='Overall benchmark summaries cover the canonical representative cells, not unmeasured lower-tier SOTA cells.',
        domain_selection_disclosure='Domains are selected on seeds 42/73. Subsequent paired comparisons on these same cells are descriptive and conditional on selection.')
    target=EVIDENCE/'m2_plan.json';assert not target.exists(),'Do not replace a frozen benchmark selection'
    write(target,plan)


if __name__=='__main__':main()
