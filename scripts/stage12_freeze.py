"""Final immutable provenance barrier before the official evaluation grid."""
from pathlib import Path
import argparse,json,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write,freeze_routes
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-models',action='store_true');args=parser.parse_args()
    target=EVIDENCE/'frozen_before_eval.json'
    assert not target.exists(),'An official freeze may not be silently replaced'
    assert not (OUT/'scan').exists(),'Official evaluation must follow the freeze'
    trained=json.loads((EVIDENCE/'training_frozen_inputs.json').read_text())
    from scripts.stage12_baseline_amendment import validated_training_files
    verified_files=validated_training_files()
    rounds=[(EVIDENCE/'operator_search_results.json','R12_opt.json','L12_opt.json')]
    if (EVIDENCE/'operator_evolution_results.json').exists():
        rounds.append((EVIDENCE/'operator_evolution_results.json','R12_evolution_opt.json','L12_opt.json'))
    if (EVIDENCE/'operator_pressure_results.json').exists():
        rounds.append((EVIDENCE/'operator_pressure_results.json','R12_pressure_opt.json','L12_pressure_opt.json'))
    searches=[(json.loads(p.read_text()),name,p,learned) for p,name,learned in rounds]
    assert any(s['genuine_consistent_gain'] for s,_,_,_ in searches),'No verified symbolic operator can be promoted'
    assert all(s['per_demand']['analytical']==searches[0][0]['per_demand']['analytical'] for s,_,_,_ in searches),'Analytical repeats differ across rounds'
    selection_path=EVIDENCE/'operator_selection.json'
    if selection_path.exists():
        selection=json.loads(selection_path.read_text())
        assert sha(EVIDENCE/'models/L12_opt.json')==selection['selected_sha256']
        assert all(sha(ROOT/p)==h for p,h in selection['searches_sha256'].items())
    else:
        eligible=[(sum(v['time_loss'] for v in s['per_demand'][str(s['selected_candidate'])].values()),p,learned)
                  for s,_,p,learned in searches if s['genuine_consistent_gain']]
        score,chosen,learned=min(eligible);source=EVIDENCE/'models'/learned;target_operator=EVIDENCE/'models/L12_opt.json'
        digest=sha(source)
        if source!=target_operator:
            if target_operator.exists():
                backup=EVIDENCE/'models/L12_previous_development_choice.json';assert not backup.exists()
                shutil.copyfile(target_operator,backup);assert sha(backup)==sha(target_operator)
            shutil.copyfile(source,target_operator);assert sha(target_operator)==digest
        selection=dict(selected_search=str(chosen.relative_to(ROOT)),selected_sha256=digest,
            per_demand_mean_time_loss=score/6,assistant_budget=6*len(searches),random_budget=6*len(searches),
            searches_sha256={str(p.relative_to(ROOT)):sha(p) for _,_,p,_ in searches})
        write(selection_path,selection)
    randoms=[(sum(v['time_loss'] for v in s['per_demand'][str(s['selected_random_candidate'])].values()),name)
             for s,name,_,_ in searches if s['selected_random_candidate'] is not None]
    assert randoms
    random_name=min(randoms)[1]
    models=json.loads((EVIDENCE/'calibrated_model_inputs.json').read_text())
    for key,name in [('dynamic_row_operator_path','L12_opt.json'),('random_row_operator_path',random_name)]:
        path=EVIDENCE/'models'/name;models[key]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path))
    model_path=EVIDENCE/'model_inputs.json'
    if model_path.exists():assert json.loads(model_path.read_text())==models
    else:write(model_path,models)
    freeze_routes()
    if args.prepare_models:
        pilot_name='final_model_selected_pilot_inputs.json' if (EVIDENCE/'full_model_config.json').exists() else 'final_model_pilot_inputs.json'
        pilot=EVIDENCE/pilot_name
        payload=dict(model_manifest_sha256=sha(model_path),controller_sha256=trained['controller_sha256'],
            configuration_source_sha256=sha(ROOT/'scripts/stage12_config.py'),official_evaluation_started=False)
        if (EVIDENCE/'full_model_config.json').exists():payload['full_model_config_sha256']=sha(EVIDENCE/'full_model_config.json')
        if pilot.exists():assert all(json.loads(pilot.read_text())[k]==v for k,v in payload.items())
        else:write(pilot,dict(time=time.time(),**payload))
        return
    full_gate='full_development_selected_gate.json' if (EVIDENCE/'full_development_selected_gate.json').exists() else 'full_development_gate.json'
    for name in (full_gate,'pilot_a1_final_gate.json','pilot_a2_final_gate.json'):
        assert json.loads((EVIDENCE/name).read_text())['passed'],'The calibrated final configuration failed a required pilot gate'
    files=dict(verified_files)
    for method in ('PPO','MAPPO','SAC'):
        directory=EVIDENCE/'rl_training'/method
        record=json.loads((directory/'complete.json').read_text())
        assert record['episodes']==24 and record['controller_sha256']==trained['controller_sha256']
        assert record['checkpoint_sha256']==sha(directory/'checkpoint.pkl')
        for name in ('checkpoint.pkl','complete.json'):
            path=directory/name;files[str(path.relative_to(ROOT))]=sha(path)
    additions=[model_path,EVIDENCE/'signal_plans_frozen.json',EVIDENCE/'operator_search_results.json',
        ROOT/'scripts/stage12_batch.py',ROOT/'scripts/stage12_freeze.py',ROOT/'scripts/stage12_operator_search.py',
        ROOT/'scripts/stage12_metric_pool.py',EVIDENCE/'evaluation_dispatch_plan.json',
        ROOT/'outputs/stage2_scorer/production_checkpoint.pkl']
    additions += [p for _,_,p,_ in searches]+[selection_path]
    additions += [ROOT/'scripts/stage12_baseline_amendment.py',EVIDENCE/'baseline_detector_amendment.json',
        EVIDENCE/'pressure_development_v2_gate.json',EVIDENCE/'signal_full_recording_equivalence_v2.json']
    additions += [EVIDENCE/name for name in ('wm_admission_amendment.json','wm_conservative_amendment.json','wm_rankonly_amendment.json','wm_config_amendment.json',
        'wm_conservative_search_registration.json','wm_conservative_search_results.json',
        'wm_rankonly_search_registration.json','wm_rankonly_search_results.json','full_model_config.json')
        if (EVIDENCE/name).exists()]
    additions += [EVIDENCE/name for name in ('full_development_gate.json','full_development_registration.json',
        'pilot_a1_final_gate.json','pilot_a2_final_gate.json','final_model_pilot_inputs.json')]
    additions += [EVIDENCE/name for name in ('full_development_selected_gate.json','final_model_selected_pilot_inputs.json') if (EVIDENCE/name).exists()]
    for entry in models.values():additions.append(ROOT/entry['path'])
    for path in additions:files[str(path.relative_to(ROOT))]=sha(path)
    route_files={str(p.relative_to(ROOT)):sha(p) for p in (OUT/'frozen_routes').glob('*/manifest.json')}
    write(target,dict(time=time.time(),controller_sha256=trained['controller_sha256'],files=files,
        routes=route_files,evaluation_seeds=[42,73],calibration_seeds=list(range(2201,2213)),
        audit_seeds=list(range(3101,3113)),operator_gain_verified=True,
        physics_pilots_preceded_freeze=True,
        disclosure='Seeds 42/73 were used for the explicitly requested physics pilot gates. Learned offsets, operators, signal plans and policy training use disjoint seeds. The official evaluation grid begins after this final freeze.'))


if __name__=='__main__':main()
