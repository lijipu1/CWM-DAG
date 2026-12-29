"""Publish completion only after empirical, visual, immutable-input and Git checks."""
from pathlib import Path
import sys,subprocess,argparse,json,collections
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *

def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True,env=dict(os.environ,GIT_OPTIONAL_LOCKS='0')).strip()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--artifact-commit',required=True);args=parser.parse_args()
    # This coordinator check starts no simulator, inference job or worker pool.
    # File hashes use the shared 1 MiB streaming reader. Keep the process OOM
    # protection; the 48 GiB admission gate remains mandatory for all experiment
    # and parallel verification workers, rather than blocking serial Git checks.
    environment()
    branch=git('branch','--show-current');assert branch=='codex/trc-stage13-robustness-ablation-20261203'
    commit=git('rev-parse',args.artifact_commit);assert commit==git('rev-parse','HEAD')
    git('merge-base','--is-ancestor','c6cec7e',commit)
    verified={}
    for name in ('results_verification.json','figures_v9_verification.json','emissions_trajectory_equivalence.json',
                 'adapter_verification.json','perception_negative_control.json','resource_runtime_verification.json','route_pairing_and_demand_audit.json','lossless_storage_verification.json'):
        value=json.loads((EVIDENCE/name).read_text());assert value['passed'],name
        if 'complete' in value:assert value['complete'],name
        verified[name]=sha(EVIDENCE/name)
    experiment_counts={'sota_smoothness_fuel_5seed.json':792,'ablation_v0_v6_results.json':300,
        'stress_asymmetric_leftturn.json':180,'stress_perception_v2x_delay.json':240,
        'cross_topology_generalization.json':150,'ct_eureka_strategy_comparison.json':180}
    for name,count in experiment_counts.items():
        experiment=json.loads((EVIDENCE/name).read_text())
        assert experiment['complete'] and experiment['expected_episodes']==experiment['observed_episodes']==len(experiment['episodes'])==count
        for condition,item in experiment['by_condition'].items():
            seeds=2 if condition=='canonical' else 5
            for method,summary in item['methods'].items():
                assert len(summary['seeds'])==seeds
                for metric in ('mean_waiting_s','mean_time_loss_s','icv_p99_s','mean_abs_jerk_mps3','mean_fuel_ml_per_vehicle','any3_conflicts','icv_collisions'):
                    stat=summary['seed_level_equal_regime_means'][metric]
                    assert stat['n']==seeds and stat['std'] is not None and stat['std']>=0 and len(stat['ci95'])==2
        verified[name]=sha(EVIDENCE/name)
    sota=json.loads((EVIDENCE/'sota_smoothness_fuel_5seed.json').read_text())
    comparisons=sota['by_condition']['representative']['paired_statistics'];assert len(comparisons)==7
    for comparison in comparisons.values():
        for metric in ('mean_waiting_s','mean_time_loss_s','icv_p99_s','mean_abs_jerk_mps3','mean_fuel_ml_per_vehicle','any3_conflicts','icv_collisions'):
            statistic=comparison[metric]
            assert statistic['paired_seed_count']==5 and 0<=statistic['two_sided_wilcoxon_p']<=statistic['holm_p']<=1
    results=json.loads((EVIDENCE/'results_verification.json').read_text())
    assert results['registered']==results['verified']==1720 and results['raw_hashes_verified']
    assert all(r['kinematics_independently_recomputed'] for r in results['episodes'])
    assert results['verifier_sha256']==sha(ROOT/'scripts/verify_stage13_results.py')
    assert results['rolling_interweaving_records_verified']==540
    shields=[r['shield_fallback_counts'] for r in results['episodes'] if r.get('shield_fallback_counts')]
    assert len(shields)==120 and all(r['independently_recomputed'] for r in shields)
    figures=json.loads((EVIDENCE/'figures_v9_verification.json').read_text())
    assert figures['observed_figures']==15 and not figures['missing'] and not figures['errors']
    assert figures['verifier_sha256']==sha(ROOT/'scripts/verify_trc_figures_v9.py')
    review=json.loads((EVIDENCE/'figures_v9_visual_review.json').read_text())
    assert review['complete'] and len(review['figures'])==15
    for name,row in review['figures'].items():
        assert row['visually_reviewed'] and row['pdf_sha256']==sha(ROOT/'figures/trc_v9'/(name+'.pdf'))
    gallery=(ROOT/'figures/trc_v9/index.html').read_text()
    assert all(name+'.pdf' in gallery and name+'.png' in gallery for name in review['figures'])
    verified['figures_v9_visual_review.json']=sha(EVIDENCE/'figures_v9_visual_review.json')
    braking=json.loads((EVIDENCE/'braking_continuity_audit.json').read_text())
    assert braking['complete'] and braking['episodes']==552 and braking['all_historical_counts_reconciled']
    assert braking['source_sha256']==sha(ROOT/'scripts/stage13_braking_continuity_audit.py')
    verified['braking_continuity_audit.json']=sha(EVIDENCE/'braking_continuity_audit.json')
    copies=json.loads((EVIDENCE/'baseline_integrity.json').read_text())['input_copies']
    assert all(sha(ROOT/p)==sha(SOURCE/p) for p in copies)
    frozen=json.loads((ROOT/'stage12_evidence/frozen_before_eval.json').read_text())['files']
    assert all(sha(ROOT/p if (ROOT/p).exists() else SOURCE/p)==h for p,h in frozen.items())
    changed=git('diff','--name-only','c6cec7e',commit).splitlines()
    assert all(p=='.gitignore' or p.startswith(('scripts/stage13_','scripts/build_trc_figures_v9.py',
        'scripts/verify_stage13_results.py','scripts/verify_trc_figures_v9.py','stage13_evidence/','figures/trc_v9/')) for p in changed)
    assert not any(Path(p).suffix in ('.md','.tex','.docx') for p in changed)
    for name,digest in verified.items():
        blob=subprocess.check_output(['git','show',commit+':stage13_evidence/'+name],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==digest
    aggregate=json.loads((EVIDENCE/'coordinator_summary_table.json').read_text());assert aggregate['complete']
    for name,digest in aggregate['sources'].items():assert sha(EVIDENCE/name)==digest
    dev=json.loads((EVIDENCE/'exact_crn_dev_selection.json').read_text())
    timing=json.loads((EVIDENCE/'execution_timing.json').read_text());assert timing['complete'] and timing['registered_comparisons']==1720
    noise=json.loads((EVIDENCE/'stress_perception_v2x_delay.json').read_text())
    robustness_counts={condition:{method:summary['sum_counts'] for method,summary in item['methods'].items()}
        for condition,item in noise['by_condition'].items()}
    revision=json.loads((EVIDENCE/'topology_lane_connectivity_revision.json').read_text());assert revision['network_rebuild_complete']
    assert sha(OUT/'topologies/Topo-B/signal_plans.json')==revision['frozen_signal_plans_sha256']
    topology=[r for r in results['episodes'] if r['id'].startswith('topology_Topo-B/')];assert len(topology)==75
    state=json.loads((EVIDENCE/'stage13_master_summary.json').read_text())
    assert state['completed_episode_count']==state['registered_episode_count']==1720
    state.update(complete=True,status='All registered experiments, independent raw-data verification, fifteen figure checks, visual review and artifact commit completed.',
        artifact_commit=commit,git_branch=branch,verified_evidence_sha256=verified,
        copied_historical_files_verified=len(copies),frozen_inputs_verified=len(frozen),
        protected_tracked_files_modified=[],manuscript_files_modified=[],source_workspace_content_writes_performed=False,
        figure_count=15,figure_text_intersections=0,figure_forbidden_tokens=0,figure_missing_pairs=0,
        figure_text_color='#000000',figure_primary_font='Times New Roman',
        figure_gallery='figures/trc_v9/index.html',
        verified_experiment_episode_counts=experiment_counts,
        simulation_safety_flags=dict(time_to_teleport=-1,collision_check_junctions=True),
        hdv_command_count=0,full_generated_denominators=True,
        scratch_cleanup_scope='Stage 11 process/environment/memory helpers and transient-output removal are reused. The Stage 12 scratch context has a hardcoded Stage 12 parent assertion, so Stage 13 preserves its finally-cleanup semantics in a local wrapper restricted to /tmp/stage13_work; frozen Stage 12 code is unchanged.',
        exact_crn_non_degenerate_dev_setting_found=dev['eligible'],
        exact_crn_fallback_to_frozen_incumbent=dev['fallback_to_frozen_incumbent'],
        scientific_success_claims=dict(non_degenerate_exact_crn_selection=False,
            complete_latent_ranker_zero_shot_transfer=False,
            universal_efficiency_superiority=False,
            zero_icv_collisions_at_every_robustness_level=all(r['V6']['icv_collisions']==0 for r in robustness_counts.values()),
            no_more_icv_collisions_than_without_branch_a_at_every_perturbed_level=all(r['V6']['icv_collisions']<=r['V6-noOcc']['icv_collisions'] for name,r in robustness_counts.items() if name!='robust_L0_Ideal')),
        robustness_safety_counts_by_severity=robustness_counts,
        topology_transfer_scope='Structural modules and frozen symbolic operator. Occupancy and NCF weights transferred without new-domain coverage claims. Original latent ranker disabled because its physical-lane input contract is incompatible.',
        topology_b_connectivity_revision=dict(all_75_old_episodes_withdrawn=True,all_75_replacements_verified=True,
            network_sha256=revision['new_network_sha256']),
        canonical_trajectory_bytes_all_identical=not state['canonical_trajectory_byte_differences'],
        canonical_required_outcomes_all_exact=not state['canonical_equivalence_failures'],
        execution_timing=timing,
        coordinator_summary_table='stage13_evidence/coordinator_summary_table.csv',
        numerical_evidence_sources=aggregate['sources'],updated_unix_time=time.time())
    write(EVIDENCE/'stage13_master_summary.json',state)
    print(json.dumps(dict(complete=True,artifact_commit=commit,summary_commit_pending=True)))

if __name__=='__main__':main()
