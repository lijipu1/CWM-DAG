"""Report scientific gates separately from provenance and historical resource incidents."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write,case_name
from scripts.stage11_resources import protect_worker,wait_for_memory


def optional(name):
    path=EVIDENCE/name
    return json.loads(path.read_text()) if path.exists() else None


def main():
    protect_worker();wait_for_memory();parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args()
    initial=optional('initial_workspace.json');unchanged=[];changed=[]
    inventory={name:record for directory in initial['protected_inventory'].values() for name,record in directory.items()}
    current_protected={str(p.relative_to(ROOT)) for directory in initial['protected_inventory']
                       for p in (ROOT/directory).rglob('*') if p.is_file()}
    added=sorted(current_protected-set(inventory))
    for name,record in inventory.items():
        path=ROOT/name
        stat=path.stat() if path.exists() else None
        # The initial inventory records metadata; do not mislabel this as a content-hash comparison.
        ok=stat is not None and stat.st_size==record[0] and stat.st_mtime_ns==record[1]
        (unchanged if ok else changed).append(name)
    gates={}
    for label,name in [('physics_A1','pilot_a1_v5_gate.json'),('physics_A2','pilot_a2_v5_gate.json'),
                       ('final_models_A1','pilot_a1_final_gate.json'),('final_models_A2','pilot_a2_final_gate.json')]:
        row=optional(name);gates[label]=row['passed'] if row else None
    searches=[optional(name) for name in ('operator_search_results.json','operator_evolution_results.json','operator_pressure_results.json')]
    gates['consistent_symbolic_gain']=any(s['genuine_consistent_gain'] for s in searches if s) if all(searches) else None
    revised=optional('guard_authority_development_gate.json')
    if revised is not None:
        gates['consistent_symbolic_gain']=bool(gates['consistent_symbolic_gain'] and revised['method_gates']['A5_CPDAG_NRCE_LLM6']['passed'])
        gates['execution_authority_revalidation']=revised['passed']
        # Separate the registered non-degradation selection rule from the
        # stronger scientific claim of a positive gain at every demand tier.
        reference=revised['per_demand']['A3_CPDAG_NRCE_DefaultOp']
        for label,method in [('strict_symbolic_gain_each_demand','A5_CPDAG_NRCE_LLM6'),
                             ('strict_full_gain_each_demand','CWM-DAG')]:
            gates[label]=all(revised['per_demand'][method][q][key]<row[key]-1e-8
                for q,row in reference.items() for key in ('waiting_time','time_loss'))
    full=optional('full_development_selected_gate.json') or optional('full_development_gate.json')
    gates['consistent_full_model_gain']=full['passed'] if full else None
    tuned=optional('signal_tuning_table.json');gates['complete_signal_search']=tuned['complete'] if tuned else None
    pressure=optional('pressure_development_v2_gate.json');gates['max_pressure_development']=pressure['passed'] if pressure else None
    equivalent=optional('signal_full_recording_equivalence_v2.json');gates['corrected_signal_runtime_equivalence']=equivalent['passed'] if equivalent else None
    training=optional('rl_training_integrity.json');gates['training_controller_identical']=training['controller_identical'] if training else None
    master=optional('trc_stage12_master_results.json');frozen=optional('frozen_before_eval.json');sources_unchanged=None
    if frozen:sources_unchanged=all((ROOT/name).exists() and sha(ROOT/name)==digest for name,digest in frozen['files'].items())
    if not master:
        # Completed scientific findings remain reportable while timing is
        # blocked. Missing timing must not hide already observed gate failures.
        regime=optional('m1_regime_summary.json')
        if regime and regime.get('complete'):
            gates['nonempty_all_penetration_viable_domain']=regime['Q_crit'] is not None
        audit=optional('conformal_audit_s12.json')
        if audit:
            coverage=audit['pooled_vehicle_coverage']
            gates['conformal_vehicle_unit_nominal']=all(
                coverage[key]['Overall']['empirical_coverage']>=target
                for key,target in [('occupancy',.995),('ncf_joint',.95)])
            gates['conformal_vehicle_unit_high_demand']=all(
                row['empirical_coverage'] is not None and row['empirical_coverage']>=target
                for key,target in [('occupancy',.995),('ncf_joint',.95)]
                for flow,row in coverage[key].items() if flow!='Overall' and int(flow)>=2000)
        gates['latency_p99_under_200ms']=None
    if master:
        gates['nonempty_all_penetration_viable_domain']=master['regime']['Q_crit'] is not None
        gates['official_ours_zero_icv_collisions']=master['ours_zero_icv_collisions']
        gates['official_full_grid_completion']=master['block1']['ours_full_completion']
        gates['disjoint_audit_full_completion']=not master['domain_transfer_audit']['incomplete_cases']
        primary=master['block1']['scenarios']
        for method in ('Signal-Control','Max-Pressure'):
            rows=[r for r in primary if r['method']==method]
            gates[method+'_official_complete_collision_free']=len(rows)==144 and all(
                r['completed']==r['generated_population'] and r['total_collisions']==0
                and r['hdv_control_commands']==0 and r['icv_control_commands']==0 for r in rows)
        peak={(tuple(r['case']),r['method']):r for r in primary if r['case'][1]==1.}
        gates['official_full_penetration_dominance']=all(
            peak[tuple(r['case']),m]['All'][key]>=r['All'][key]
            for r in primary if r['method']=='CWM-DAG' and r['case'][1]==1.
            for m in ('Signal-Control','Max-Pressure') for key in ('waiting_time','time_loss'))
        gates['conformal_nominal_observed']=all(master['conformal_audit']['pooled_coverage'][key]['Overall']['empirical_coverage']>=target
            for key,target in [('occupancy',.995),('ncf',.95),('ncf_controlled_context',.95)])
        gates['conformal_nominal_high_demand']=all(row['empirical_coverage'] is not None and row['empirical_coverage']>=target
            for key,target in [('occupancy',.995),('ncf',.95),('ncf_controlled_context',.95)]
            for flow,row in master['conformal_audit']['pooled_coverage'][key].items() if flow!='Overall' and int(flow)>=2000)
        gates['conformal_vehicle_unit_nominal']=all(
            master['conformal_audit']['pooled_vehicle_coverage'][key]['Overall']['empirical_coverage']>=target
            for key,target in [('occupancy',.995),('ncf_joint',.95)])
        gates['conformal_vehicle_unit_high_demand']=all(
            row['empirical_coverage'] is not None and row['empirical_coverage']>=target
            for key,target in [('occupancy',.995),('ncf_joint',.95)]
            for flow,row in master['conformal_audit']['pooled_vehicle_coverage'][key].items()
            if flow!='Overall' and int(flow)>=2000)
        gates['latency_p99_under_200ms']=all(r['p99_ms']<=200 for r in master['latency']['results']['CWM-DAG'].values())
        gates['full_model_best_mean_efficiency']=all(
            master['tables']['CWM-DAG']['Overall']['All'][key]<=master['tables'][method]['Overall']['All'][key]
            for key in ('waiting_time','time_loss') for method in master['method_groups']['ablation'])
    figure=optional('figures_v8/verification.json')
    manifest=EVIDENCE/'figures_v8/manifest.json'
    gates['figures_verified_and_synced']=bool(figure and figure['passed'] and figure['synced']
        and figure.get('requested_suite_complete') and figure.get('figures')==13
        and master and manifest.exists()
        and figure.get('manifest_sha256')==sha(manifest)
        and figure.get('master_sha256')==sha(EVIDENCE/'trc_stage12_master_results.json')
        and figure.get('verifier_sha256')==sha(ROOT/'scripts/verify_trc_figures_v8.py'))
    resource=optional('resource_audit_current.json')
    transfer=optional('transfer_cleanup_audit.json')
    gates['official_transfer_and_cleanup']=bool(transfer['passed'] and master
        and transfer['master_sha256']==sha(EVIDENCE/'trc_stage12_master_results.json')) if transfer else None
    retired=optional('first_grid_retirement.json');retired_integrity=None
    if retired:
        prefix='outputs/stage12_trc_final/scan/'
        relocated='outputs/stage12_trc_final/superseded_pre_guard_authority_scan/'
        mismatches=[]
        for record in retired['completed']:
            assert record['path'].startswith(prefix)
            path=ROOT/(relocated+record['path'][len(prefix):])
            if not path.exists() or sha(path)!=record['sha256']:mismatches.append(str(path.relative_to(ROOT)))
        retired_integrity=dict(completed_records=len(retired['completed']),unchanged=not mismatches,mismatches=mismatches,
            interrupted_runs=len(retired['interrupted']),unstarted_runs=retired['expected_runs']-len(retired['completed'])-len(retired['interrupted']))
    rl_retired=optional('rl_contract_retirement.json');rl_archive_integrity=None
    if rl_retired:
        checks={str(Path(row['archive_path'])/'complete.json'):row['completion_sha256']
                for row in rl_retired['retired_rl_runs']}
        checks.update(rl_retired['retained_completion_sha256'])
        checks.update({'outputs/stage12_trc_final/superseded_receding_rl_m2_training/'+name:digest
            for name,digest in rl_retired['prior_training_completion_sha256'].items()})
        mismatches=[name for name,digest in checks.items() if not (ROOT/name).exists() or sha(ROOT/name)!=digest]
        equivalence=optional('rl_contract_configuration_equivalence.json')
        validation=optional('rl_contract_validation.json')
        revision=optional('rl_contract_revision.json')
        rl_archive_integrity=dict(checked=len(checks),unchanged=not mismatches,mismatches=mismatches,
            retired_evaluation_runs=len(rl_retired['retired_rl_runs']),
            retired_training_runs=len(rl_retired['prior_training_completion_sha256']),
            retained_unaffected_runs=len(rl_retired['retained_completion_sha256']),
            configuration_equivalence=equivalence['passed'] if equivalence else None,
            validation_integrity=validation['integrity_passed'] if validation else None,
            controller_source_unchanged=revision['controller_sha256']==rl_retired['controller_sha256']==sha(ROOT/'src/control/conflict_gap_controller.py') if revision else None)
        gates['rl_contract_revision_provenance']=bool(revision and not mismatches and equivalence['passed']
            and validation['integrity_passed'] and rl_archive_integrity['controller_source_unchanged'])
    report=dict(time=time.time(),complete=master is not None and gates['figures_verified_and_synced'],
        scientific_gates=gates,all_required_scientific_gates_passed=all(value is True for value in gates.values()),
        frozen_sources_unchanged=sources_unchanged,
        protected_history=dict(checked=len(inventory),unchanged_count=len(unchanged),changed=changed,added=added,
            untouched_by_metadata_and_inventory=not changed and not added,
            check='File size and nanosecond modification time against the initial inventory; not a full content-hash proof.'),
        resource_history=resource,resource_incident=optional('admission_violation.json'),
        available_figure_review=optional('figures_v8/partial_verification.json'),
        transfer_cleanup_audit=dict(passed=transfer['passed'],observed_runs=transfer['observed_runs'],
            critical_file_checks=transfer['critical_file_checks'],errors=transfer['errors']) if transfer else None,
        superseded_first_grid=retired_integrity,
        superseded_rl_contract=rl_archive_integrity,
        manuscript_edited_by_stage12=False,
        limitations=['The requested physics pilots used seeds 42/73 before the final learned-model freeze; this is disclosed, not an untouched holdout claim.',
            'The registered development selection rule requires per-demand non-degradation and a positive overall mean gain. Separate strict-gain checks report whether every demand tier actually improves; they do not change selection or evaluation.',
            'Resource violations during historical diagnostic pilots remain recorded and cannot be erased by later compliant execution.'])
    report['all_execution_requirements_passed']=bool(report['all_required_scientific_gates_passed']
        and sources_unchanged and not changed and not added and resource
        and resource['observed_resource_compliance_passed'])
    write(EVIDENCE/('execution_progress.json' if args.partial else 'stage12_integrity.json'),report)
    print(json.dumps(dict(complete=report['complete'],gates=gates,protected_changed=len(changed),protected_added=len(added))))


if __name__=='__main__':main()
