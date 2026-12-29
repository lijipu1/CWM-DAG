"""Registered cases and module-aligned configurations; no test-based selection."""
from scripts.stage13_common import ROOT, SOURCE, OUT, EVIDENCE, write, sha
import json, copy

SOTA = ('NonCoop-Rule','Signal-Control','Max-Pressure','VTL-Phase','FCFS-AIM','VP-DFST',
        'PPO','MAPPO','SAC','DreamerV3-Actor','CGC-Statutory','CWM-DAG')
REP_METHODS = ('NonCoop-Rule','Signal-Control','Max-Pressure','VTL-Phase','PPO','DreamerV3-Actor','CGC-Statutory','CWM-DAG')
VARIANTS = ('V0','V1','V2','V3','V4','V5','V6','V6-noOcc','V6-noNCF','Random-18')
REGIMES = ((1200,.4),(1600,.6),(2000,.4),(2000,.8),(2400,.8),(3000,1.))
SEEDS = (42,73,101,202,303)
DEV_REGIMES = ((1400,.6),(1600,.6),(2000,.8),(2400,.8))
# Registered before observing any Stage 13 development result. The zero
# corridor reference and five progressively open alternatives are all retained.
DEV_GRID = (
    dict(wm_candidate_margin=0.,wm_net_benefit_relax_s=0.,wm_seconds_weight=.25),
    dict(wm_candidate_margin=.15,wm_net_benefit_relax_s=0.,wm_seconds_weight=.25),
    dict(wm_candidate_margin=.15,wm_net_benefit_relax_s=.15,wm_seconds_weight=.50),
    dict(wm_candidate_margin=.30,wm_net_benefit_relax_s=.15,wm_seconds_weight=.50),
    dict(wm_candidate_margin=.30,wm_net_benefit_relax_s=.25,wm_seconds_weight=1.),
    dict(wm_candidate_margin=.50,wm_net_benefit_relax_s=.25,wm_seconds_weight=1.))
LEVELS = {'L0_Ideal':(0.,0.,0.),'L1_NoiseOnly':(.5,.3,0.),
          'L2_Delay100_Noise':(.5,.3,.1),'L3_Delay200_Noise':(1.,.5,.2)}

def config(method, setting=None):
    from scripts.stage12_config import calibrated_gap_config
    if method not in VARIANTS: return calibrated_gap_config(method)
    # Common model identities are essential: adding a structural module must
    # not also silently change its occupancy or tail calibration.
    cfg = calibrated_gap_config('CWM-DAG')
    level = int(method[1]) if method.startswith('V') else 5
    cfg.update(icv_dynamic_row_enabled=level>=1,reciprocal_passby_enabled=level>=1,
        reciprocal_upstream_precommit=level>=2,nrce_enabled=level>=3,nrce_two_regime=level>=3,
        ncf_promotion=level>=3,icv_compatible_burst_enabled=level>=4,
        icv_upstream_hold_certificate_enabled=level>=4,wm_counterfactual_scorer_enabled=level>=6)
    if level < 5: cfg['dynamic_row_operator_path'] = None
    if method == 'Random-18':
        models=json.loads((ROOT/'stage12_evidence/model_inputs.json').read_text())
        entry=models['random_row_operator_path']; assert sha(ROOT/entry['path'])==entry['sha256']
        cfg['dynamic_row_operator_path']=str(ROOT/entry['path'])
    if level >= 6:
        if setting is None:
            selection=json.loads((EVIDENCE/'exact_crn_dev_selection.json').read_text())
            # Failed calibration retains the frozen full-model incumbent as a
            # disclosed negative result; test outcomes never choose parameters.
            setting=selection['configuration']
        cfg.update(setting)
    if method=='V6-noOcc': cfg['occupancy_model_path']=None
    if method=='V6-noNCF': cfg.update(ncf_model_path=None,ncf_promotion=False)
    return cfg

def register():
    frozen=EVIDENCE/'protocol.json'
    if frozen.exists():
        existing=json.loads(frozen.read_text())
        assert existing['historical_master_sha256']==sha(SOURCE/'stage12_evidence/trc_stage12_master_results.json')
        assert existing['dev_grid']==list(DEV_GRID)
        return existing['jobs']
    assert not list(OUT.glob('dev_*/*/*/metrics.json')),'Cannot register a fresh protocol after observing development results'
    master=json.loads((SOURCE/'stage12_evidence/trc_stage12_master_results.json').read_text())
    jobs=[]
    def add(group,method,case,**kw):
        job=dict(group=group,method=method,case=list(case),**kw)
        job['id']=group+'/'+('_'.join(str(v) for v in case))+'/'+method
        jobs.append(job)
    for method in SOTA:
        for case in master['benchmark_cases']: add('canonical',method,case)
    for method in REP_METHODS:
        for q,p in REGIMES:
            for seed in SEEDS: add('representative',method,(q,p,seed))
    for method in VARIANTS:
        for q,p in REGIMES:
            for seed in SEEDS: add('ablation',method,(q,p,seed))
    for i,setting in enumerate(DEV_GRID):
        for q,p in DEV_REGIMES:
            for seed in (2201,2202): add('dev_%d'%i,'V6',(q,p,seed),setting=setting)
    for q,p in DEV_REGIMES:
        for seed in (2201,2202): add('dev_reference','V5',(q,p,seed))
    for condition in ('tidal70','tidal80','left50'):
        for method in ('Signal-Control','Max-Pressure','V4','Random-18','V5','V6'):
            for q,p in ((1600,.6),(2000,.8)):
                for seed in range(501,506): add('stress_'+condition,method,(q,p,seed),stress=condition)
    for severity in LEVELS:
        for method in ('NonCoop-Rule','Max-Pressure','V6-noOcc','V6'):
            for q,p in ((1200,.4),(1600,.6),(2000,.8)):
                for seed in range(601,606): add('robust_'+severity,method,(q,p,seed),severity=severity)
    for topology,regimes in [('Topo-A',((1000,.4),(1600,.6),(2000,.8))),('Topo-B',((800,.4),(1200,.6),(1600,.8)))]:
        for method in ('NonCoop-Rule','Signal-Control','Max-Pressure','V0','V6'):
            for q,p in regimes:
                for seed in range(701,706): add('topology_'+topology,method,(q,p,seed),topology=topology)
    for seed in (42,73):add('peak_showcase','CGC-Statutory',(3000,.8,seed))
    record=dict(schema='stage13_protocol_v1',jobs=jobs,dev_grid=DEV_GRID,
        dev_selection_rule='Reject any ICV collision or incompletion; require changed choices > 0 and no increase in paired mean waiting, time loss, ICV P99, Any-3, harsh brakes or jerk versus V5; minimize mean time loss, then P99, then index. If none qualify, retain all failures and do not invent an eligible configuration.',
        statistic_unit='Independent route seed within regime; sample std ddof=1, Student t 95% CI; paired two-sided Wilcoxon with Holm correction.',
        geometry_and_physical_certificates_unchanged=True,
        no_eligible_dev_candidate_policy=dict(configuration=dict(wm_candidate_margin=0.,wm_net_benefit_relax_s=0.,wm_seconds_weight=.1),
            source='Frozen Stage 12 incumbent',label='CWM-DAG Full, frozen incumbent after failed nondegenerate calibration',
            reason='Complete downstream comparisons without selecting a safety/efficiency regression or using test outcomes. Report failure to activate Exact-CRN explicitly.',
            registered_before_positive_corridor_dev_results=True),
        peak_showcase_addendum='Two absent CGC-Statutory p80 peak episodes required for Figures 8 and 9; other peak cells use hash-verified frozen outputs.',
        historical_master_sha256=sha(SOURCE/'stage12_evidence/trc_stage12_master_results.json'))
    write(EVIDENCE/'protocol.json',record)
    return jobs
