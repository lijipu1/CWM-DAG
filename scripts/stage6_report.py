#!/usr/bin/env python3
"""Independent full-population Stage 6 audit and reproducible report."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage6_ablation_benchmark import OUT,EVIDENCE,ARMS,TRAIN,DEV,DENSE,CHECKPOINT,case_dir,selection_key,aggregate_training,digest,write
from scripts.stage2_report import rows,differences,summarize
GPU=ROOT/'outputs/stage6_gpu_dreamer'
DEST=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch')
read=lambda p:json.loads(Path(p).read_text())

def main():
    assert read(OUT/'status.json')['stage']=='complete'
    results=read(OUT/'heldout/results.json');refs=('native',*ARMS)
    aggregate={a:dict(cases=0,six_safety_pass_cases=0,all_original_gates_pass_cases=0,all_arrived_cases=0,
        rolling_count=0,rolling_denominator=0,reciprocal_audit=Counter()) for a in ARMS}
    pooled={a:{r:[] for r in refs} for a in ARMS};scoring={a:dict(ICV=[],HDV=[]) for a in ARMS};parity={};paired={}
    import csv
    for case in results:
        identity=(case['flow'],case['penetration'],case['seed']);folder=case_dir(OUT/'heldout',identity)
        cars={a:rows(folder/a/'pair/controlled/vehicle_summary.csv') for a in ARMS}
        natives=[];demands=[]
        for arm,m in case['arms'].items():
            pair=folder/arm/'pair';native=rows(pair/'native_baseline/vehicle_summary.csv')
            natives.append(digest(pair/'native_baseline/vehicle_summary.csv'));demands.append(digest(pair/'demand/traffic.rou.xml'))
            assert len(cars[arm])==len(native)==m['completion']['generated_vehicle_count']
            assert len(m['all_original_gates'])==14
            m['all_vehicle_comparisons']={}
            for ref in refs:
                d=differences(cars[arm],native if ref=='native' else cars[ref]);pooled[arm][ref].extend(d)
                m['all_vehicle_comparisons'][ref]=summarize(d)
            m['all_vehicle_native_deltas']=m['all_vehicle_comparisons']['native']
            for key in ('wm_ranked_clusters','wm_changed_choice_count','wm_promoted_count','wm_reranked_count','wm_vetoed_count','skipped_noop_candidate'):
                m['reciprocal_audit'].setdefault(key,0)
            m['failed_safety_gates']=[k for k,v in m['safety_gates'].items() if not v]
            m['failed_original_gates']=[k for k,v in m['all_original_gates'].items() if not v]
            m['all_vehicle_count']=len(cars[arm]);m['all_vehicle_completed_count']=sum(r['completed'].lower()=='true' for r in cars[arm].values())
            m['raw_safety_counts']={kind:{k:v for k,v in read(pair/kind/'episode_summary.json').items() if k.endswith('_count') and any(w in k for w in ('collision','teleport','overlap','braking','deceleration'))} for kind in ('controlled','native_baseline')}
            with (pair/'paired_vehicle_deltas.csv').open() as f:
                for r in csv.DictReader(f):scoring[arm][r['vehicle_type']].append(dict(vehicle_type=r['vehicle_type'],waiting_time=float(r['waiting_time_delta']),time_loss=float(r['time_loss_delta'])))
            a=aggregate[arm];a['cases']+=1;a['all_arrived_cases']+=bool(m['completion']['all_arrived'])
            a['six_safety_pass_cases']+=all(m['safety_gates'].values());a['all_original_gates_pass_cases']+=all(m['all_original_gates'].values())
            a['rolling_count']+=m['rolling']['rolling_count'];a['rolling_denominator']+=m['rolling']['denominator'];a['reciprocal_audit'].update(m['reciprocal_audit'])
        paired[folder.name]=dict(native_csv_identical=len(set(natives))==1,demand_identical=len(set(demands))==1)
        parity[folder.name]={f'stage{stage}':{arm:(folder/arm/'pair/controlled/vehicle_summary.csv').read_bytes()==(case_dir(ROOT/f'outputs/stage{stage}_paired_v1/heldout',identity)/arm/'pair/controlled/vehicle_summary.csv').read_bytes() for arm in ARMS[:2]} for stage in (3,4,5)}
    for arm,a in aggregate.items():
        a['rolling_passby_rate']=a['rolling_count']/a['rolling_denominator'] if a['rolling_denominator'] else 0.
        a['all_vehicle_comparisons']={r:summarize(v) for r,v in pooled[arm].items()}
        a['paired_deltas']=summarize(scoring[arm]['ICV']+scoring[arm]['HDV'])
        for key in ('wm_ranked_clusters','wm_changed_choice_count','wm_promoted_count','wm_reranked_count','wm_vetoed_count','skipped_noop_candidate'):a['reciprocal_audit'].setdefault(key,0)
    assert all(all(x.values()) for x in paired.values())
    assert all(all(x.values()) for case in parity.values() for x in case.values())
    frozen=read(EVIDENCE/'frozen_before_heldout.json');before=read(EVIDENCE/'before.json')
    other=ROOT.parent/'traffic_control_v348_training_linux_20261103/v348_v235'
    other_status=subprocess.check_output(['git','-C',str(other),'status','--porcelain=v1','--untracked-files=all'],text=True)
    changes=[p for p,h in before['assets'].items() if digest(ROOT/p)!=h]
    frozen_changes=[p for p,h in frozen['files'].items() if digest(Path(p))!=h]
    training_frozen=read(GPU/'training_frozen_inputs.json')
    training_changes=[p for p,h in training_frozen['files'].items() if digest(Path(p))!=h]
    data_stat=dict(mtime_ns=Path('/data').stat().st_mtime_ns,ctime_ns=Path('/data').stat().st_ctime_ns)
    integrity=dict(protected_assets=len(before['assets']),protected_asset_changes=changes,frozen_changes=frozen_changes,
        training_frozen_changes=training_changes,other_worktree_status_unchanged=other_status==before['protected_status'],
        other_worktree_head_unchanged=subprocess.check_output(['git','-C',str(other),'rev-parse','HEAD'],text=True).strip()==before['protected_head'],
        data_directory_metadata_unchanged=data_stat==before['data_stat'],data_writes_by_this_experiment=False,
        data_evidence_limit='Directory metadata is corroboration, not a system-wide write audit; all job outputs and caches are worktree-local.',
        disabled_csv_parity=parity,paired_inputs=paired)
    assert not changes and not frozen_changes and not training_changes and integrity['other_worktree_status_unchanged'] and integrity['other_worktree_head_unchanged']
    llm=read(OUT/'llm_leaderboard.json');random=read(OUT/'random_leaderboard.json');selection=read(OUT/'selection.json')
    assert len(llm)==len(random)==6
    assert selection['llm']==min(llm,key=lambda k:selection_key(llm[k],selection['r_G1']))
    assert selection['random']==min(random,key=lambda k:selection_key(random[k],selection['r_G1']))
    calls=[]
    for gen in (1,2,3):
        directory=OUT/f'generation_{gen}';usage=read(directory/'usage.json');assert usage['returncode']==0
        assert read(directory/'started.json')['cli_attempts']==1 and len(read(directory/'raw_answer.json')['candidates'])==2
        calls.append({k:v for k,v in usage.items() if k not in ('stdout','stderr')})
    assert len(list(OUT.glob('generation_*/started.json')))==3
    losses=[json.loads(line) for step in (256,512,768,1024) for line in (GPU/f'step_{step}/updates.jsonl').read_text().splitlines()]
    deltas=[json.loads(line) for step in (256,512,768,1024) for line in (GPU/f'step_{step}/parameter_deltas.jsonl').read_text().splitlines()]
    assert len(losses)==len(deltas)==len({r['update'] for r in losses})==1024
    assert all(math.isfinite(v) for r in losses for v in r['metrics'].values())
    assert all(math.isfinite(v) for r in deltas for v in r['delta_l2'].values())
    blocks=[read(GPU/f'step_{step}/update_audit.json') for step in (256,512,768,1024)]
    assert sum(x['after']['updates']-x['before']['updates'] for x in blocks)==1024
    assert all(v['changed']>0 and v['delta_l2']>0 for b in blocks for v in b['groups'].values())
    board=read(GPU/'checkpoint_leaderboard.json');cp=read(GPU/'checkpoint_selection.json')
    assert str(cp['step'])==min(board,key=lambda k:selection_key(board[k],cp['r_G1']))
    assert digest(Path(cp['path']))==frozen['checkpoint']['sha256']==cp['sha256']
    assert frozen['operator_frozen_at']<frozen['checkpoint_frozen_at']<read(OUT/'status_heldout_started.json')['timestamp']
    replay=read(GPU/'replay_audit.json');assert len(replay)==12 and all(r['finite'] and r['reward_exact'] and r['hdv_nonzero_actions']==0 for r in replay)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,8),layout='constrained')
    keys=[k for k in losses[0]['metrics'] if 'loss' in k and any(w in k for w in ('dyn','rew','con','policy','value','total'))]
    if not keys:keys=[k for k in losses[0]['metrics'] if 'loss' in k][:8]
    for key in keys[:10]:axes[0].plot(range(1,1025),[r['metrics'].get(key,np.nan) for r in losses],label=key,alpha=.7,lw=.7)
    axes[0].set(xlabel='CUDA updates',ylabel='Loss',title='Stage 6: all 1,024 finite joint updates');axes[0].legend(fontsize=7,ncol=2)
    for key in deltas[0]['delta_l2']:axes[1].plot(range(1,1025),[r['delta_l2'][key] for r in deltas],label=key)
    axes[1].set(xlabel='CUDA updates',ylabel='L2 delta from production parent');axes[1].legend(ncol=5,fontsize=8)
    fig.savefig(EVIDENCE/'loss_curves.png',dpi=160);plt.close(fig)
    training=[]
    for case in TRAIN:
        folder=case_dir(OUT/'train',case);entry=dict(case=case,arms={})
        for arm in (ARMS[0],ARMS[2],*llm,*random):
            pair=folder/arm/'pair';m=read(folder/arm/'metrics.json')
            m['all_vehicle_native_deltas']=summarize(differences(rows(pair/'controlled/vehicle_summary.csv'),rows(pair/'native_baseline/vehicle_summary.csv')))
            entry['arms'][arm]=m
        training.append(entry)
    assert len(list((OUT/'train').glob('*/*/metrics.json')))==70
    assert len(list((OUT/'heldout').glob('*/*/metrics.json')))==42
    gpu=dict(updates=1024,blocks=blocks,finite_loss_records=len(losses),parameter_delta_records=len(deltas),
        replay=replay,checkpoint_selection=cp,checkpoint_leaderboard=board,
        pretrain_real_inference=read(GPU/'pretrain_real_smoke.json'),finetuned_real_inference=read(GPU/'finetuned_real_smoke.json'),
        determinism=read(GPU/'trajectory_determinism.json'),
        sampled_frame_equivalent_epochs=1024*4*32/sum(r['frames'] for r in replay))
    report=dict(stage=6,complete=True,formal_blind_acceptance_claimed=False,blind_seeds_used=False,
        aggregate=aggregate,cases=results,training=training,selection=selection,llm_leaderboard=llm,random_leaderboard=random,
        actual_cli_calls=3,llm_calls=calls,gpu=gpu,integrity=integrity,tests=(EVIDENCE/'pytest_final.log').read_text())
    write(EVIDENCE/'result.json',report)
    lines=['# Stage 6 实测报告','',
        '本轮完成四项修复、70 场训练候选配对、12 场离散 CP-DAG 回放、1024 次 CUDA 联合更新、8 场训练检查点比较和 42 场 DEV 配对。没有运行盲测，未改变原安全或验收门槛。','',
        '## DEV 结果','',
        '| 组别 | 六项安全通过场景 | 全部14项通过场景 | 全体ICV time loss相对native（秒） | 计分窗ICV time loss（秒） | ICV任一指标超2秒 | 滚动通行 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,a in aggregate.items():
        icv=a['all_vehicle_comparisons']['native']['ICV'];window=a['paired_deltas']['ICV']
        lines.append(f"| {arm} | {a['six_safety_pass_cases']}/6 | {a['all_original_gates_pass_cases']}/6 | {icv['time_loss']['mean_delta_s']:.6f} | {window['time_loss']['mean_delta_s']:.6f} | {icv['either_metric_over_2s_count']} | {a['rolling_count']}/{a['rolling_denominator']} ({a['rolling_passby_rate']:.2%}) |")
    lines+=['','所有均值按车辆数汇总。逐场六项安全、14项原门槛、完整车辆清单对应计数、原始安全事件数和对每个对照组的差值见 result.json。未通过的场景全部保留。','',
        '## 世界模型是否真正改变选择','','| 组别 | 排名 | 改变选择 | 提升 | 改选候选 | 否决 | 跳过零变化 |','|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS[4:]:
        c=aggregate[arm]['reciprocal_audit'];lines.append('| '+arm+' | '+' | '.join(str(c[k]) for k in ('wm_ranked_clusters','wm_changed_choice_count','wm_promoted_count','wm_reranked_count','wm_vetoed_count','skipped_noop_candidate'))+' |')
    lines+=['','## 训练选择与修复','',
        f"LLM严格调用3次，每次2个候选。随机臂以2026112606生成6个候选。训练胜者为 {selection['llm']} 和 {selection['random']}，只使用五个注册训练场景。G1训练滚动通行率为 {selection['r_G1']:.6f}，活跃条件要求至少增加0.015。两臂采用同一组输出界限与选择公式。",'',
        f"胜者活跃合作条件通过情况：LLM为 {selection['llm_key'][1]==0}，随机臂为 {selection['random_key'][1]==0}。若未通过，仍按预注册的排序规则报告胜者，不把失败改写为达标。",'',
        f"检查点只在两组密集训练场景比较，选中 step_{cp['step']}。SHA256 为 `{cp['sha256']}`。冻结记录先于DEV启动。",'',
        '候选和当前方案对活动边使用对称奖励。入场时刻变化不超过1毫秒的方案被排除，相同顺序及四位小数时刻签名只保留最低分候选。WM走廊只放宽净收益判断，原物理、安全、HDV和后悔界限检查仍必须全部通过。', '',
        '每个候选从单个后验单独想象，vmap中的PRNG key完全相同。小型官方RSSM和生产检查点均验证相同动作严格同分。在线后验使用前次动作；候选、后验和回放使用同一套槽位编码。回放采集关闭连续RL接口，用实际CP-DAG计划记录动作，HDV和不可控槽位动作均为零。', '',
        '12场回放包含8场0.35概率的合格候选探索和4场贪心锚点。每场均核验有限观测、动作界限、零HDV动作和精确-0.02奖励语义。4个256步训练块记录每次损失与九组参数相对父模型的L2变化，图见 loss_curves.png。', '',
        f"本次实际采样帧数折算为约 {gpu['sampled_frame_equivalent_epochs']:.2f} 个全缓冲遍历量；以真实帧数计算，不沿用规格中的约11轮估计。窗口随机采样不等于顺序遍历。", '',
        '## 验证与边界','',
        f"G0/G0c的逐车CSV与Stage 3、4、5逐字节一致。{len(before['assets'])}个受保护文件哈希一致，旧工作树状态与运行前一致。/data没有本任务写入，目录元数据核对结果为 {integrity['data_directory_metadata_unchanged']}；该检查不代表对其他进程写入的全系统审计。",'',
        '原请求虽称12个盲测种子，但明确列出了18个不同种子。本轮按全部18个排除。历史Stage 1—5证据未覆盖或改写。', '',
        '通过工程测试不等于通过正式交通验收。任何未过门槛仍是失败，DEV结果不能宣称盲测泛化。','',
        '测试记录：','```text',report['tests'].strip(),'```','']
    (EVIDENCE/'report.md').write_text('\n'.join(lines))
    for p in [OUT/'registration.json',OUT/'mock_preflight.json',OUT/'selection.json',OUT/'llm_leaderboard.json',OUT/'random_leaderboard.json',*OUT.glob('L6_*.json'),*OUT.glob('R6_*.json')]:shutil.copyfile(p,EVIDENCE/p.name)
    for gen in (1,2,3):shutil.copytree(OUT/f'generation_{gen}',EVIDENCE/f'generation_{gen}',dirs_exist_ok=True)
    gd=EVIDENCE/'gpu';gd.mkdir(exist_ok=True)
    for name in ('protocol.json','replay_audit.json','checkpoint_selection.json','checkpoint_leaderboard.json','gpu_samples.jsonl','pretrain_real_smoke.json','finetuned_real_smoke.json','trajectory_determinism.json','training_frozen_inputs.json'):shutil.copyfile(GPU/name,gd/name)
    write(gd/'all_update_losses.json',losses);write(gd/'all_parameter_deltas.json',deltas)
    DEST.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(EVIDENCE/'report.md',DEST/'codex_stage6_report.md');shutil.copyfile(EVIDENCE/'result.json',DEST/'codex_stage6_result.json')
    print(json.dumps({a:{k:m[k] for k in ('six_safety_pass_cases','all_original_gates_pass_cases','rolling_passby_rate')} for a,m in aggregate.items()},indent=2))
if __name__=='__main__':main()
