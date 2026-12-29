"""Promote only a completed, preregistered full-model development candidate."""
from pathlib import Path
import json,sys,time,types
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write,case_name
from scripts.stage11_resources import protect_worker,wait_for_memory

SELECTOR='''    if raw.get('wm_counterfactual_scorer_enabled'):
        selection=json.loads((ROOT/'stage12_evidence/full_model_config.json').read_text())
        assert sha(ROOT/selection['search_results_path'])==selection['search_results_sha256']
        settings=selection['configuration']
        assert set(settings)=={'wm_seconds_weight','wm_candidate_margin','wm_net_benefit_relax_s'}
        assert 0<settings['wm_seconds_weight']<=.5
        assert settings['wm_candidate_margin']==settings['wm_net_benefit_relax_s']==0.
        raw.update(settings)
'''


def main():
    protect_worker();wait_for_memory()
    assert not (EVIDENCE/'frozen_before_eval.json').exists()
    search_path=EVIDENCE/'wm_rankonly_search_results.json'
    result=json.loads(search_path.read_text());assert result['passed'],'No full model meets the original development criterion'
    selected=next(r for r in result['candidates'] if r['index']==result['selected_index']);assert selected['passed']
    destination=EVIDENCE/'full_model_config.json';assert not destination.exists(),'Do not silently replace a selected configuration'
    trained=json.loads((EVIDENCE/'training_frozen_inputs.json').read_text())
    source=ROOT/'scripts/stage12_config.py';old_text=source.read_text();before=sha(source)
    assert before==trained['files']['scripts/stage12_config.py']
    backup=EVIDENCE/'before_wm_admission_fix/stage12_config.py';backup.write_text(old_text);assert sha(backup)==before
    write(destination,dict(configuration=selected['configuration'],selected_index=selected['index'],
        search_results_path=str(search_path.relative_to(ROOT)),search_results_sha256=sha(search_path),
        role='Nonzero world-model ranking weight within strictly improving analytical candidates; applies identically to Full CWM-DAG and NoOcc.'))
    assert old_text.count('    return raw\n')==1
    source.write_text(old_text.replace('    return raw\n',SELECTOR+'    return raw\n'))
    previous=types.ModuleType('stage12_before_model_selection');previous.__file__=str(source)
    exec(compile(old_text,str(source),'exec'),previous.__dict__)
    from scripts.stage12_config import calibrated_gap_config
    preserved={}
    for method in ('PPO','MAPPO','SAC','DreamerV3-Actor','CGC-Statutory','A1_Dynamic_ICV_ROW',
                   'A2_CPDAG_NoNRCE','A3_CPDAG_NRCE_DefaultOp','A4_CPDAG_NRCE_Random6','A5_CPDAG_NRCE_LLM6'):
        assert previous.calibrated_gap_config(method)==calibrated_gap_config(method),method
        preserved[method]=True
    actual_paths=[];model_actions={}
    for row in selected['runs']:
        case=row['case'];folder=OUT/f'operator_dev_wm_rankonly_{selected["index"]}'/case_name(case)/'CWM-DAG'
        effective=json.loads((folder/'gap_config.json').read_text())
        expected=calibrated_gap_config('CWM-DAG');expected['reciprocal_explore_seed']=case[2]
        assert effective==expected,'Selected runtime settings differ from the evaluated settings'
        actual_paths.append(folder/'gap_config.json')
        audit=json.loads((folder/'pair/controlled/runtime/conflict_gap_audit.json').read_text())['reciprocal_passby']
        for key,value in audit.items():
            if key.startswith('wm_'):model_actions[key]=model_actions.get(key,0)+value
    gate=EVIDENCE/'full_development_selected_gate.json'
    write(gate,dict(**selected,source_search_sha256=sha(search_path),analytical_per_demand=result['analytical_per_demand'],
        effective_configuration_verified=True,world_model_activity=model_actions,
        initial_full_model_gate_preserved='stage12_evidence/full_development_gate.json',
        criterion='Same per-demand two-metric noninferiority, strict overall time-loss gain, full completion and zero ICV collisions. Selection-set evidence, not independent test evidence.'))
    checks=[destination,search_path,gate,backup,*actual_paths]
    write(EVIDENCE/'wm_config_amendment.json',dict(time=time.time(),
        training_manifest_sha256=sha(EVIDENCE/'training_frozen_inputs.json'),
        changes={'scripts/stage12_config.py':dict(before=before,after=sha(source))},
        validation_sha256={str(p.relative_to(ROOT)):sha(p) for p in checks},
        controller_sha256=trained['controller_sha256'],preserved_configurations=preserved,
        reason='Read the selected, hashed world-model ranking parameters for the scorer-enabled Full/NoOcc variants only. All three trained policy configurations and the analytical/symbolic ablations are exactly equal before and after this addition.',
        effective_selected_development_configs_equal=True))
    from scripts.stage12_baseline_amendment import validated_training_files
    validated_training_files()


if __name__=='__main__':main()
