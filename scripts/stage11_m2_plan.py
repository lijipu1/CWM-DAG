"""Freeze the M1-defined domain and disjoint Stage 11 curriculum routes."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import OUT,EVIDENCE,FLOWS,PENS,sha,write,case_name,config_for
from scripts.stage11_resources import protect_worker


def domains(m):
    """User-authorized waiting crossover, with the original strict subset retained."""
    primary=[];strict=[]
    for q in FLOWS:
        row=m['crossovers']['by_flow'][str(q)]
        waiting=row['p_star_by_metric']['All_waiting_time']
        joint=row['p_star_joint']
        for p in PENS:
            cell=m['tables'][str(q)][str(p)]
            complete=cell['Ours']['completion_pct']==100
            wins=cell['Ours']['All']['waiting_time']<cell['Signal-Control']['All']['waiting_time']
            if waiting is not None and p>=waiting and complete and wins:
                primary.append((q,p))
            if joint is not None and p>=joint and complete:
                assert row['signal_win_at_each_p'][str(p)]
                strict.append((q,p))
    assert set(strict)<=set(primary)
    return primary,strict


def build():
    protect_worker()
    summary=EVIDENCE/'m1_summary.json'
    audit=EVIDENCE/'integrity_verification.json'
    m=json.loads(summary.read_text());a=json.loads(audit.read_text())
    assert m['complete'] and len(m['scenarios'])==324
    assert a['data_integrity_passed'] and a['complete_matrix']
    assert m['ours_zero_icv_collisions']
    cross=m['crossovers'];domain,domain_joint_strict=domains(m)
    assert len(domain)==27 and len(domain_joint_strict)==25
    curriculum=[];calibration=[];latency=[]
    for i,q in enumerate(FLOWS):
        allowed=[p for flow,p in domain if flow==q]
        if not allowed:
            raise RuntimeError(f'No viable cell at Q={q}; cannot honestly construct the requested six-demand curriculum')
        for j in range(4):
            curriculum.append((q,allowed[round(j*(len(allowed)-1)/3)],2101+4*i+j))
        p=next((p for p in allowed if p>=.8),allowed[-1])
        latency.append((q,p,42))
        # Coverage checks deliberately retain HDVs even if the viable domain
        # at a peak flow contains only p=1. They are checks, not training data.
        calibration.extend((q,pen,3101+2*i+j) for j,pen in enumerate((.6,.8)))
    plan=dict(m1_summary_sha256=sha(summary),m1_integrity_sha256=sha(audit),
              domain=domain,evaluation=[(q,p,s) for q,p in domain for s in (42,73)],
              domain_joint_strict=domain_joint_strict,
              evaluation_joint_strict=[(q,p,s) for q,p in domain_joint_strict for s in (42,73)],
              curriculum=curriculum,calibration=calibration,latency=latency,
              definition='Primary Omega_SF: p >= All_waiting_time crossover, 100% Ours completion across both seeds, and lower pooled all-vehicle stopped waiting than Signal-Control. Explicitly authorized after M1; not a time-loss dominance claim.',
              definition_joint_strict=cross['definition'],Q_crit_grid=cross['Q_crit_grid'],
              domain_selection_disclosure='Both domains are selected from M1 evaluation outcomes. Paired tests on the same cases are descriptive, conditional on selection.',
              m1_resource_compliance_passed=a['resource_compliance_passed'],
              m1_historical_resource_failures=a['guarded_runtime_resources']['violations'])
    if (EVIDENCE/'m2_calibration_plan.json').exists():
        from scripts.stage11_calibration import registered_calibration
        assert registered_calibration()['calibration']==[list(c) for c in calibration]
    dest=EVIDENCE/'m2_plan.json'
    if dest.exists():assert json.loads(dest.read_text())==json.loads(json.dumps(plan))
    else:write(dest,plan)
    import yaml
    from src.traffic.config import load_traffic_config
    from src.traffic.route_generator import generate_routes
    records={}
    for case in curriculum+calibration:
        directory=OUT/'frozen_routes'/case_name(case)
        manifest=directory/'manifest.json'
        if manifest.exists():
            row=json.loads(manifest.read_text())
            assert all(sha(directory/'demand'/n)==h for n,h in row['sha256'].items())
        else:
            (directory/'demand').mkdir(parents=True,exist_ok=False)
            raw=config_for(case,directory)
            config=directory/'config.yaml';config.write_text(yaml.safe_dump(raw,sort_keys=False))
            generate_routes(load_traffic_config(config,ROOT))
            row=dict(case=case,source='Stage 8 TrafficConfig/generate_routes contract; disjoint Stage 11 seeds',
                     sha256={p.name:sha(p) for p in (directory/'demand').iterdir()},
                     generated_population=len(ET.parse(directory/'demand/traffic.rou.xml').getroot().findall('vehicle')))
            write(manifest,row)
        records[case_name(case)]=row
    path=EVIDENCE/'m2_frozen_routes.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(records))
    else:write(path,records)
    print(json.dumps(dict(domain_cells=len(domain),evaluation_scenarios=len(plan['evaluation']),training_episodes=24,calibration_scenarios=12)))


if __name__=='__main__':build()
