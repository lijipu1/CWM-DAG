"""Evidence-gated capability curriculum. No gate is replaced by elapsed steps."""
from __future__ import annotations
import math


def stage1_pool(episodes):
    pool=[e for e in episodes if e['flow'] in (800,1000) and e['penetration']>=.6
          and not e.get('behavior_policy_path')
          and not e.get('behavior_intervention')
          and e.get('exploration_std') is not None and e['exploration_std']<=.05
          and e.get('exploration_gate')==0]
    if not pool:
        raise ValueError('Stage 1 needs verified low-noise 800/1000, p60/p80/p100 replay; no full-pool fallback')
    return pool


def stage_settings(stage,progress,credit,overshoot_max=.25):
    progress=min(max(float(progress),0),1)
    common=dict(interval_s=.4,one_step_weight=1.,causal_horizon_weight=True)
    if stage==1:
        return dict(common,credit=(0.,0.),aux_weight=0.,aux_backbone_grad=0.,
                    reward_weight=0.,multi_step_weight=0.,backbone_lr_scale=1.)
    if stage==2:
        # Quantized linear ramp limits recompilation while preserving the schedule.
        ramp=round(progress*4)/4
        return dict(common,credit=(0.,0.),aux_weight=.2,aux_backbone_grad=0.,
                    reward_weight=1.,multi_step_weight=min(.05,overshoot_max)+max(0,overshoot_max-.05)*ramp,
                    backbone_lr_scale=1.)
    if stage==3:
        return dict(common,credit=(credit['near_weight'],credit['overdue_weight']),aux_weight=1.,
                    aux_backbone_grad=.15,reward_weight=1.,multi_step_weight=overshoot_max,backbone_lr_scale=.1)
    raise ValueError('Invalid model stage')


def r2_pass(report):
    return report['auc_over2_icv']>=.75 and report['mae_tl_icv']<report['mae_tl_train_constant']


def gate(stage,report,history):
    mse=report['open_loop_mse']
    if stage==1:
        passed=mse['1']['model']<.75*mse['1']['persistence']
        return bool(passed),dict(one_step_ratio=mse['1']['model']/max(mse['1']['persistence'],1e-12))
    if stage==2:
        recent=[h['token_reward_mse'] for h in history[-3:]]
        stable=(len(recent)==3 and all(math.isfinite(v) for v in recent)
                and max(recent)-min(recent)<=.2*max(sum(recent)/3,1e-8))
        passed=all(mse[str(k)]['model']<mse[str(k)]['persistence'] for k in (1,5)) and stable
        return bool(passed),dict(token_reward_stable=stable,token_reward_recent=recent)
    if stage==3:
        return bool(r2_pass(report)),dict(original_r2=True)
    raise ValueError('Invalid model stage')


def actor_stage(step,total):
    if total<3 or not 1<=step<=total: raise ValueError('Actor curriculum needs all three horizons')
    first=max(1,total//4);second=max(first+1,total//2)
    if step<=first: return dict(stage='4A',horizon=5,anchor_weight=.05,update_duals=False,gate_enabled=False)
    if step<=second: return dict(stage='4B',horizon=10,anchor_weight=0.,update_duals=False,gate_enabled=False)
    return dict(stage='4C',horizon=20,anchor_weight=0.,update_duals=True,gate_enabled=True)
