"""Immutable registration of trained Stage 11 models before evaluation."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import EVIDENCE,sha,write,case_name,gap_config,TEMPLATE


def freeze():
    from scripts.stage11_m2_metrics import METHODS
    plan=json.loads((EVIDENCE/'m2_plan.json').read_text())
    assert sha(EVIDENCE/'m1_summary.json')==plan['m1_summary_sha256']
    assert sha(EVIDENCE/'integrity_verification.json')==plan['m1_integrity_sha256']
    files=[ROOT/n for n in ('src/control/conflict_gap_controller.py','src/baselines/rl_marl_baselines.py',
           'src/baselines/trc_sota_controllers.py','src/baselines/rule_episode_runner.py',
           'scripts/stage11_benchmark.py','scripts/stage11_m2_benchmark.py','scripts/stage11_native_ssm.py',
           'data/sumo/chongqing_full.net.xml','data/sumo/chongqing_full_signal82.net.xml')]
    for method in ('PPO','MAPPO','SAC'):
        directory=EVIDENCE/'rl_training'/method
        done=json.loads((directory/'complete.json').read_text());assert done['episodes']==24
        assert done['checkpoint_sha256']==sha(directory/'checkpoint.pkl')
        files.extend((directory/'checkpoint.pkl',directory/'complete.json'))
    audit=EVIDENCE/'conformal_highflow_audit.json'
    assert json.loads(audit.read_text())['complete']
    files.extend((audit,EVIDENCE/'m2_plan.json',EVIDENCE/'m2_frozen_routes.json'))
    files.append(EVIDENCE/'m1_frozen_final.json')
    legacy=EVIDENCE/'legacy_preclaim_runs.json'
    m1_audit=json.loads((EVIDENCE/'integrity_verification.json').read_text())
    assert sha(legacy)==m1_audit['legacy_preclaim_provenance']['manifest_sha256']
    files.append(legacy)
    if (EVIDENCE/'m2_calibration_plan.json').exists():files.append(EVIDENCE/'m2_calibration_plan.json')
    registration=EVIDENCE/'m2_calibration_registration.json'
    if registration.exists():
        registered=json.loads(registration.read_text())
        assert all(sha(ROOT/name)==digest for name,digest in registered['pre_run_files'].items())
        files.append(registration)
    files.extend(ROOT/'scripts'/name for name in (
        'stage11_resources.py','stage11_accelerators.py','stage11_fast_order.py',
        'stage11_hdv_cache.py','stage11_travel_cache.py','stage11_grant_index.py',
        'stage11_m2_plan.py','stage11_opportunities.py','stage11_calibration.py',
        'stage11_conformal.py','stage11_m2_batch.py','stage11_monitor.py',
        'stage11_m2_metrics.py','stage11_m2_integrity.py','stage11_latency.py'))
    files.extend((EVIDENCE/'m2_waiting_domain_authorization.json',
                  ROOT/'tests/test_stage11_waiting_domain.py'))
    files.extend((EVIDENCE/'accelerators').glob('*.json'))
    files.extend((ROOT/'outputs/stage11_trc_peak/ssm_runtime').glob('compact_ssm.so'))
    files.append(EVIDENCE/'ssm_source_audit/native_cache_verification.json')
    stage8=ROOT/'stage8_evidence/frozen_before_eval.json'
    checkpoint=json.loads(stage8.read_text())['checkpoint']
    checkpoint_path=Path(checkpoint['path']);checkpoint_path.relative_to(ROOT)
    assert sha(checkpoint_path)==checkpoint['sha256']
    files.extend((stage8,checkpoint_path,TEMPLATE,ROOT/'configs/rule_baseline.yaml'))
    files.extend(ROOT/name for name in (
        'src/control/reciprocal_passby.py','src/control/hdv_occupancy_model.py',
        'src/control/ncf_model.py','src/wmrl/counterfactual_passby_scorer.py',
        'src/wmrl/dreamer_traffic.py','src/wmrl/obs.py','scripts/wmrl_train_dreamer_joint.py',
        'src/baselines/rule_controller.py','src/phase/grant_manager.py'))
    for case in plan['evaluation']:files.append(EVIDENCE/'opportunities'/f'{case_name(case)}.json')
    for entry in json.loads((EVIDENCE/'model_inputs.json').read_text()).values():
        path=Path(entry['path']);files.append(path)
        if path.suffix=='.npz':files.append(path.with_suffix('.json'))
    config={method:gap_config(method) for method in METHODS}
    for cfg in config.values():
        for key,value in cfg.items():
            if key.endswith('_path') and value and (ROOT/value).is_file():files.append(ROOT/value)
    frozen=dict(created_at=time.time(),files={str(p.relative_to(ROOT)):sha(p) for p in set(files)},
                effective_configs=config,plan=plan,training_seeds=list(range(2101,2125)),
                calibration_seeds=list(range(3101,3113)),evaluation_seeds=[42,73])
    path=EVIDENCE/'frozen_before_m2_eval.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['files']==frozen['files'] and old['effective_configs']==config
    else:write(path,frozen)


if __name__=='__main__':freeze()
