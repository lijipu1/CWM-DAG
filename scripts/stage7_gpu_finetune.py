"""Stage 7 discrete replay and exactly 1,024 CUDA updates on GPU 2.

The tested Stage 6 trainer and posterior enrollment are reused with explicitly
redirected Stage 7 destinations. No Stage 6 output function is called with its
original destination. Parent participates in checkpoint selection.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import stage6_gpu_finetune as legacy
from scripts.stage7_train_benchmark import run_pair,environment
from scripts.stage7_operator_evolution import selection_key,folder
from scripts.stage7_tail_diagnosis import sha,write
from scripts.stage2_report import rows,differences,summarize
from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate

EXPERIMENT=ROOT/'outputs/stage7_evolution_v1'
OUT=ROOT/'outputs/stage7_gpu_dreamer'
PARENT=legacy.CHECKPOINT
COLLECTION=((800,.6,1001),(1000,.8,1002),(1200,1.,1003),(1400,.6,1004),
            (1200,.2,1005),(1200,.4,1006),(1200,.1,1007),(1400,1.,1008))
ANCHORS=(COLLECTION[1],COLLECTION[2],COLLECTION[3],COLLECTION[7])
EPISODES=[('explore',c,.35) for c in COLLECTION]+[('greedy',c,0.) for c in ANCHORS]
# Registered training seeds distinct from the replay collection seed set.
VALIDATION=((1400,.2,17),(1400,.8,21))
ARM='G5_NRCE_FinetunedGPU_WM'


def raw_paths():
    return [folder(OUT/'collection',case,f'{mode}_s{case[2]}')/'replay.npz' for mode,case,_ in EPISODES]


def enrolled_paths():
    return [OUT/'enrolled'/f'{mode}_s{case[2]}'/'replay.npz' for mode,case,_ in EPISODES]


class Collector(legacy.DiscreteCollector):
    def observe(self,controller,vehicles,now):
        # Decisions may defer a vehicle after managed_ids was assembled.
        # Its scheduled slot is not an executed action. Exclude it from this
        # passive observer's mask immediately, without changing the controller.
        previous=controller.managed_ids
        controller.managed_ids=previous-controller.deferred
        try:
            super().observe(controller,vehicles,now)
        finally:
            controller.managed_ids=previous


def configure_legacy_destinations():
    legacy.OUT=OUT
    legacy.raw_replay_paths=raw_paths
    legacy.replay_paths=enrolled_paths
    assert legacy.OUT.is_relative_to(ROOT/'outputs') and 'stage7' in str(legacy.OUT)


def selected_inputs():
    selection=json.loads((EXPERIMENT/'selection.json').read_text())
    registration=json.loads((EXPERIMENT/'registration.json').read_text())
    op=selection['operators'][selection['llm']]
    operator=Path(op['path']);assert sha(operator)==op['sha256']
    config=Path(registration['config'])
    assert all(sha(p)==h for p,h in json.loads((EXPERIMENT/'frozen_training_inputs.json').read_text()).items())
    return operator,config


def aggregate_checkpoint(root):
    full=[];strict=stage=safety=rolling=denominator=0;max_tl=0.;details=[]
    for case in VALIDATION:
        d=folder(root,case,ARM);pair=d/'pair'
        m=json.loads((d/'metrics.json').read_text());c=json.loads((pair/'paired_comparison.json').read_text())
        strict+=c['no_regression_passed'];stage+=m['stage_acceptance'];safety+=all(m['safety_gates'].values())
        max_tl=max(max_tl,c['paired_delta']['icv_unjustified']['maximum_time_loss_regression_seconds'])
        full.extend(differences(rows(pair/'controlled/vehicle_summary.csv'),rows(pair/'native_baseline/vehicle_summary.csv')))
        base=folder(EXPERIMENT/'train',case,'G0_Statutory')/'pair'
        assert (pair/'native_baseline/vehicle_summary.csv').read_bytes()==(base/'native_baseline/vehicle_summary.csv').read_bytes()
        rate=paired_rolling_rate(json.loads((base/'controlled/runtime/passby_passages.json').read_text()),
            json.loads((pair/'controlled/runtime/passby_passages.json').read_text()))
        rolling+=rate['rolling_count'];denominator+=rate['denominator'];details.append(dict(case=case,metrics=m))
    population=summarize(full)
    return dict(no_regression_pass_cases=int(strict),stage_acceptance_pass_cases=int(stage),
        six_safety_pass_cases=int(safety),max_unjustified_tl_regression_s=max_tl,
        icv_over_2s_count=population['ICV']['either_metric_over_2s_count'],
        icv_tl_mean_delta_s=population['ICV']['time_loss']['mean_delta_s'],
        rolling_passby_rate=rolling/denominator if denominator else 0.,cases=details,full_population=population)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('all','collect','context','train','evaluate'),default='all')
    ap.add_argument('--episode',type=int);ap.add_argument('--block',type=int);ap.add_argument('--step',type=int)
    a=ap.parse_args();environment(a.phase in ('context','train','evaluate'))
    configure_legacy_destinations();OUT.mkdir(exist_ok=True);operator,config=selected_inputs()
    spec=dict(model_seed=17,batch_size=4,batch_length=32,gate_enabled=False,updates_per_iteration=256,
        evaluation_action='mean_stress',compact_history_replay=True,eval_interval=8,
        operator=str(operator),operator_sha256=sha(operator),rl_delay_reference='receding_v2',
        parent_checkpoint=str(PARENT),parent_sha256=sha(PARENT),gpu=2,updates=1024,blocks=4,
        collection=EPISODES,selection_cases=VALIDATION,selection_includes_parent=True,
        reward='-0.02*(ICV_tl+.25*ICV_wait_over2s+HDV_tl)',
        action_semantics='executed discrete CP-DAG plans; immediately deferred slots excluded')
    if a.phase=='collect':
        mode,case,prob=EPISODES[a.episode];collector=Collector(case,operator,prob)
        run_pair(OUT/'collection',case[0],case[2],f'{mode}_s{case[2]}',operator,case[1],
            overrides=json.loads(config.read_text()),collector=collector,explore_prob=prob)
        return
    if a.phase=='context':legacy.enroll_context();return
    if a.phase=='train':
        d=OUT/f'step_{a.block*256}';d.mkdir()
        parent=PARENT if a.block==1 else OUT/f'step_{(a.block-1)*256}/checkpoint.pkl'
        context=None if a.block==1 else OUT/f'step_{(a.block-1)*256}/context_cache'
        legacy.train(spec,d,parent,enrolled_paths(),context)
        audit=json.loads((d/'update_audit.json').read_text())
        assert audit['after']['updates']-audit['before']['updates']==256
        assert all(v['changed']>0 and v['delta_l2']>0 for v in audit['groups'].values())
        return
    if a.phase=='evaluate':
        from src.wmrl.counterfactual_passby_scorer import LiveDreamerRanker
        cp=PARENT if a.step==0 else OUT/f'step_{a.step}/checkpoint.pkl'
        ranker=LiveDreamerRanker(cp,ROOT,platform='cuda',expected_sha256=sha(cp))
        raw=json.loads(config.read_text());raw['wm_counterfactual_scorer_enabled']=True
        for case in VALIDATION:
            d=folder(OUT/'selection'/f'step_{a.step}',case,ARM)
            if (d/'metrics.json').exists():continue
            run_pair(OUT/'selection'/f'step_{a.step}',case[0],case[2],ARM,operator,case[1],
                overrides=raw,live_ranker=ranker)
        return
    def child(args,log):
        with (OUT/log).open('x') as f:
            subprocess.run([sys.executable,__file__,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    if not (OUT/'protocol.json').exists():write(OUT/'protocol.json',spec)
    def collect(i):
        if raw_paths()[i].exists():return
        child(['--phase','collect','--episode',str(i)],f'collect_{i:02}.log')
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(collect,range(12)))
    legacy.verify_replays()
    if not (OUT/'context_enrollment.json').exists():child(['--phase','context'],'context_enrollment.log')
    frozen=OUT/'training_frozen_inputs.json'
    if not frozen.exists():
        files=[*ROOT.glob('src/**/*.py'),*ROOT.glob('scripts/stage7*.py'),ROOT/'scripts/stage6_gpu_finetune.py',
               *raw_paths(),*enrolled_paths(),PARENT,operator,config]
        write(frozen,dict(time=time.time(),files={str(p):sha(p) for p in files}))
    def verify():assert all(sha(p)==h for p,h in json.loads(frozen.read_text())['files'].items())
    for block in range(1,5):
        verify()
        if (OUT/f'step_{block*256}/update_audit.json').exists():continue
        write(OUT/'status.json',dict(stage='training',block=block,completed_updates=(block-1)*256))
        child(['--phase','train','--block',str(block)],f'train_{block}.log')
    board={}
    for step in (0,256,512,768,1024):
        verify();d=OUT/'selection'/f'step_{step}'
        if not all((folder(d,c,ARM)/'metrics.json').exists() for c in VALIDATION):
            child(['--phase','evaluate','--step',str(step)],f'evaluate_{step}.log')
        board[step]=aggregate_checkpoint(d);write(OUT/'checkpoint_leaderboard.json',board)
    winner=min(board,key=lambda k:selection_key(board[k]));cp=PARENT if winner==0 else OUT/f'step_{winner}/checkpoint.pkl'
    verify();write(OUT/'checkpoint_selection.json',dict(step=winner,path=str(cp),sha256=sha(cp),cases=VALIDATION,
        keys={k:selection_key(m) for k,m in board.items()},timestamp=time.time(),training_only=True))
    write(OUT/'status.json',dict(stage='complete',updates=1024,selected_step=winner))

if __name__=='__main__':main()
