"""Explicit calibrated model selection; never silently falls back to old models."""
from pathlib import Path
import json
from scripts.stage10_benchmark import gap_config

ROOT=Path(__file__).resolve().parents[1]


def calibrated_gap_config(method):
    raw=gap_config('Ours' if method in ('CWM-DAG','A6_Full_Ours') else method)
    symbolic=method in ('CWM-DAG','A6_Full_Ours','A5_CPDAG_NRCE_LLM6','A_NoOccWM','A4_CPDAG_NRCE_Random6')
    filename='model_inputs.json' if symbolic else 'calibrated_model_inputs.json'
    models=json.loads((ROOT/'stage12_evidence'/filename).read_text())
    from scripts.stage12_benchmark import sha
    for key in ('occupancy_model_path','ncf_model_path'):
        if raw.get(key):
            entry=models[key]
            path=ROOT/entry['path']
            assert sha(path)==entry['sha256']
            assert sha(path.with_suffix('.json'))==entry['metadata_sha256']
            raw[key]=str(path)
    if method in ('CWM-DAG','A6_Full_Ours','A5_CPDAG_NRCE_LLM6','A_NoOccWM'):
        entry=models['dynamic_row_operator_path'];path=ROOT/entry['path']
        assert sha(path)==entry['sha256']
        raw['dynamic_row_operator_path']=str(path)
    if method=='A4_CPDAG_NRCE_Random6':
        entry=models['random_row_operator_path'];path=ROOT/entry['path']
        assert sha(path)==entry['sha256']
        raw['dynamic_row_operator_path']=str(path)
    raw.update(icv_compatible_burst_enabled=True,icv_upstream_hold_certificate_enabled=True,
               reciprocal_active_limit=16,reciprocal_cluster_limit=2)
    if method in ('PPO','MAPPO','SAC','DreamerV3-Actor'):
        assert raw.get('rl_enabled')
        # A finite voluntary delay is measured from its first admission
        # reference; repeated actions cannot renew the same wait forever.
        raw['rl_delay_reference']='admission_v3'
    if raw.get('wm_counterfactual_scorer_enabled'):
        selection=json.loads((ROOT/'stage12_evidence/full_model_config.json').read_text())
        assert sha(ROOT/selection['search_results_path'])==selection['search_results_sha256']
        settings=selection['configuration']
        assert set(settings)=={'wm_seconds_weight','wm_candidate_margin','wm_net_benefit_relax_s'}
        assert 0<settings['wm_seconds_weight']<=.5
        assert settings['wm_candidate_margin']==settings['wm_net_benefit_relax_s']==0.
        raw.update(settings)
    return raw
