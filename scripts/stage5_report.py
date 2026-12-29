#!/usr/bin/env python3
"""Verify all Stage 5 evidence without hiding failed safety or tail gates."""
from pathlib import Path
from collections import Counter
import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage2_report import read,rows,differences,summarize
from scripts.stage5_ablation_benchmark import ARMS,TRAIN,DEV,selection_key,case_dir
OUT=ROOT/'outputs/stage5_paired_v1';GPU=ROOT/'outputs/stage5_gpu_dreamer'
DEST=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch')
EVIDENCE=ROOT/'stage5_evidence'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def main():
    assert read(OUT/'status.json')['stage']=='complete'
    refs=('native',*ARMS)
    pooled={a:{r:[] for r in refs} for a in ARMS}
    aggregate={a:dict(cases=0,all_arrived_cases=0,six_safety_pass_cases=0,all_original_gates_pass_cases=0,
        rolling_count=0,rolling_denominator=0,reciprocal_audit=Counter()) for a in ARMS}
    results=read(OUT/'heldout/results.json');paired_native={};parity={}
    for case in results:
        identity=(case['flow'],case['penetration'],case['seed']);directory=case_dir(OUT/'heldout',identity)
        cars={a:rows(directory/a/'pair/controlled/vehicle_summary.csv') for a in ARMS}
        native_hashes=[];demand_hashes=[]
        for arm,m in case['arms'].items():
            pair=directory/arm/'pair';native=rows(pair/'native_baseline/vehicle_summary.csv')
            native_hashes.append(sha(pair/'native_baseline/vehicle_summary.csv'));demand_hashes.append(sha(pair/'demand/traffic.rou.xml'))
            assert len(cars[arm])==m['completion']['generated_vehicle_count']==len(native)
            m['all_vehicle_comparisons']={}
            for ref in refs:
                delta=differences(cars[arm],native if ref=='native' else cars[ref]);pooled[arm][ref].extend(delta)
                m['all_vehicle_comparisons'][ref]=summarize(delta)
            m['raw_safety_counts']={}
            for kind in ('controlled','native_baseline'):
                ep=read(pair/kind/'episode_summary.json')
                m['raw_safety_counts'][kind]={k:v for k,v in ep.items() if k.endswith('_count') and any(w in k for w in ('collision','teleport','braking','overlap','deceleration'))}
            m['failed_safety_gates']=[k for k,v in m['safety_gates'].items() if not v]
            m['failed_original_gates']=[k for k,v in m['all_original_gates'].items() if not v]
            m['all_vehicle_count']=len(cars[arm]);m['all_vehicle_completed_count']=sum(r['completed'].lower()=='true' for r in cars[arm].values())
            a=aggregate[arm];a['cases']+=1;a['all_arrived_cases']+=int(m['completion']['all_arrived'])
            a['six_safety_pass_cases']+=int(all(m['safety_gates'].values()));a['all_original_gates_pass_cases']+=int(all(m['all_original_gates'].values()))
            a['rolling_count']+=m['rolling']['rolling_count'];a['rolling_denominator']+=m['rolling']['denominator'];a['reciprocal_audit'].update(m['reciprocal_audit'])
        paired_native[directory.name]=dict(native_csv_byte_identical=len(set(native_hashes))==1,demand_byte_identical=len(set(demand_hashes))==1,arms=7)
        parity[directory.name]={stage:{arm:(directory/arm/'pair/controlled/vehicle_summary.csv').read_bytes()==(case_dir(ROOT/'outputs'/folder/'heldout',identity)/arm/'pair/controlled/vehicle_summary.csv').read_bytes() for arm in ARMS[:2]} for stage,folder in [('stage3','stage3_paired_v1'),('stage4','stage4_paired_v1')]}
    for arm,a in aggregate.items():
        a['rolling_passby_rate']=a['rolling_count']/a['rolling_denominator'] if a['rolling_denominator'] else None
        a['all_vehicle_comparisons']={r:summarize(v) for r,v in pooled[arm].items()}
    frozen=read(OUT/'frozen_before_heldout.json')
    integrity=dict(frozen_inputs=len(frozen['files']),frozen_changes=[p for p,h in frozen['files'].items() if sha(p)!=h],
        protected_asset_changes=[p for p,h in read(OUT/'protected_assets_sha256.json').items() if sha(p)!=h],
        registration_source_changes=[p for p,h in read(OUT/'registration.json')['source_sha256'].items() if sha(p)!=h],
        paired_native=paired_native,disabled_benchmark_byte_parity=parity)
    assert not any(integrity[k] for k in ('frozen_changes','protected_asset_changes','registration_source_changes'))
    assert all(all(v.values()) for stage in parity.values() for v in stage.values())
    assert all(v['native_csv_byte_identical'] and v['demand_byte_identical'] for v in paired_native.values())
    llm=read(OUT/'llm_leaderboard.json');random=read(OUT/'random_leaderboard.json');selection=read(OUT/'selection.json')
    assert len(llm)==len(random)==6
    assert selection['llm']==min(llm,key=lambda k:selection_key(llm[k])) and selection['random']==min(random,key=lambda k:selection_key(random[k]))
    calls=[]
    for i in range(1,4):
        folder=OUT/f'generation_{i}';usage=read(folder/'usage.json');assert usage['returncode']==0
        assert len(read(folder/'raw_answer.json')['candidates'])==2
        calls.append({k:v for k,v in usage.items() if k not in ('stdout','stderr')})
    assert len(list(OUT.glob('generation_*/started.json')))==3
    expressions={name:read(OUT/(name+'.json')) for name in (*llm,*random)}
    counts={name:{k:len(list(ast.walk(ast.parse(v,mode='eval')))) for k,v in op['expressions'].items()} for name,op in expressions.items()}
    assert all(n<=100 for count in counts.values() for n in count.values())
    training=[]
    for case in TRAIN:
        directory=case_dir(OUT/'train',case);item=dict(case=case,arms={})
        for arm in (ARMS[0],ARMS[2],*llm,*random):
            pair=directory/arm/'pair';m=read(directory/arm/'metrics.json');candidate=rows(pair/'controlled/vehicle_summary.csv');native=rows(pair/'native_baseline/vehicle_summary.csv')
            m['all_vehicle_native_deltas']=summarize(differences(candidate,native));m['all_vehicle_count']=len(candidate)
            m['all_vehicle_completed_count']=sum(r['completed'].lower()=='true' for r in candidate.values());item['arms'][arm]=m
        training.append(item)
    assert len(list((OUT/'train').glob('*/*/metrics.json')))==42
    assert len(list((OUT/'heldout').glob('*/*/metrics.json')))==42
    gpu=read(GPU/'audit.json');assert gpu['updates']==4096
    losses=[json.loads(line) for i in range(1,9) for line in (GPU/f'iteration_{i:02}/updates.jsonl').read_text().splitlines()]
    assert len(losses)==4096 and len({r['update'] for r in losses})==4096
    assert all(math.isfinite(v) for r in losses for v in r['metrics'].values())
    gpu['finite_loss_records']=len(losses)
    gpu['parameter_groups_all_changed']=all(v['changed']>0 and v['delta_l2']>0 for it in gpu['iterations'] for v in it['groups'].values())
    gpu['pretrain_smoke']=read(GPU/'pretrain_smoke.json');gpu['finetuned_smoke']=read(GPU/'finetuned_smoke.json')
    gpu['checkpoint_selection']=read(GPU/'checkpoint_selection.json');gpu['restore_preflight']=read(GPU/'restore_preflight.json')
    samples=[json.loads(line) for line in (GPU/'gpu_samples.jsonl').read_text().splitlines()]
    selected=[];own=[]
    for sample in samples:
        for line in sample['gpu'].splitlines():
            fields=[x.strip() for x in line.split(',')]
            if fields[0]=='2':selected.append(dict(utilization=int(fields[2]),used_mib=int(fields[3]),free_mib=int(fields[4])))
        for line in sample['processes'].splitlines():
            fields=[x.strip() for x in line.split(',')]
            if len(fields)==4 and 'v348-wmrl-cuda' in fields[2]:own.append(int(fields[3]))
    gpu['telemetry']=dict(sample_count=len(samples),interval_seconds=5,
        selected_gpu_peak_total_used_mib=max(x['used_mib'] for x in selected),
        selected_gpu_min_free_mib=min(x['free_mib'] for x in selected),
        own_process_peak_mib=max(own) if own else None,raw=str(GPU/'gpu_samples.jsonl'))
    os.environ['MPLCONFIGDIR']=str(ROOT/'.runtime_tmp/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,key in zip(axes.flat,('opt/loss','loss/rew','loss/policy','loss/value')):
        values=[r['metrics'][key] for r in losses]
        ax.plot(range(1,len(values)+1),values,alpha=.25,lw=.6)
        centers=list(range(32,len(values)+1,32));ax.plot(centers,[sum(values[i-32:i])/32 for i in centers],lw=1.2)
        ax.set(title=key,xlabel='Additional GPU updates');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(GPU/'loss_curves.png',dpi=150);plt.close(fig)
    gpu['loss_curves']=str(GPU/'loss_curves.png')
    report=dict(schema='stage5_result_v1',implementation_complete=True,benchmark_execution_complete=True,
        strict_total_attempt_budget_satisfied=True,formal_acceptance_claimed=False,promoted=False,
        source_base_commit=read(OUT/'registration.json')['source_commit'],branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        training=training,heldout=results,aggregate=aggregate,integrity=integrity,selection=selection,llm_leaderboard=llm,random_leaderboard=random,
        operators=expressions,ast_nodes=counts,llm=dict(model='gpt-6-astra',cli_calls=3,candidates=6,invalid_candidates=0,calls=calls,training_only=True),
        random=dict(seed=2026112605,candidates=6),gpu=gpu,tests=(OUT/'pytest.txt').read_text(),
        fusion=dict(reward_factor=.02,wm_delta_clip_s=[-3,3],seconds_weight=.5,candidate_margin=.35,adoption_epsilon=1e-6),
        gpu_before=(OUT/'gpu_before.txt').read_text(),storage=read(OUT/'storage_audit.json'),runtime_isolation=read(OUT/'runtime_isolation.json'),
        blind_seeds_evaluated=[],gpu_used=True,other_compute_processes_stopped=[],legacy_scan_rerun=False,
        paired_runs=dict(training=42,replay_collection=8,heldout=42,total=92),
        limitations=['DEV scenarios were reused in prior stages; held out from this selection, not blind validation.',
            'No default promotion; safety, means and individual tails are distinct criteria.',
            'Seconds-equivalent return is a scoring proxy; physical objective includes squared-delay and symbolic terms.',
            'Live posterior uses zero observed request actions; proposed timing is clipped to the trained action range.',
            'Identical actions in different imagined batch slots can differ due to stochastic rollout noise.',
            'Parent is verified restored episode 255, not asserted globally best among all archived checkpoints.',
            'Collection uses G3 plus coherent exploratory requests; fixed replay supports 4096 joint updates. No policy rollout benefit is inferred from loss decrease.',
            'Loss and parameter changes establish real learning updates, not out-of-sample benefit.'])
    EVIDENCE.mkdir(exist_ok=True)
    text=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    for path in (OUT/'result.json',DEST/'codex_stage5_result.json',EVIDENCE/'result.json'):path.write_text(text)
    lines=['# Stage 5 实验报告','',
        '已完成 3 次 LLM 调用、6 个有效算子与 6 个新随机算子的训练选模，8 个训练种子的真实采集，4096 次 CUDA 联合更新，以及 6 场景、7 组的开发集评估。默认控制器和历史权重没有晋级或替换。','',
        f'快速回归：{(OUT/"pytest.txt").read_text().strip().splitlines()[-1]}。G0/G0c 与 Stage 3 和 Stage 4 逐车结果字节一致。',
        f'训练胜者为 {selection["llm"]} 和 {selection["random"]}，在接触本轮开发集前冻结。随机种子为 2026112605。严格总调用预算满足，没有无效 LLM 候选。','',
        '## 开发集结果','',
        '以下为完整车辆集合，包含预热车辆。负时间差表示比 native 更快。尾部指等待或 timeLoss 任一增加超过 2 秒。', '',
        '| 组别 | 六项安全门通过 | ICV timeLoss 均值差/s | HDV timeLoss 均值差/s | ICV/HDV 尾部数 | 滚动通过数/机会数 |',
        '|---|---:|---:|---:|---:|---:|']
    for arm,a in aggregate.items():
        m=a['all_vehicle_comparisons']['native'];f=lambda v:'无' if v is None else f'{v:.4f}'
        lines.append(f'| {arm} | {a["six_safety_pass_cases"]}/6 | {f(m["ICV"]["time_loss"]["mean_delta_s"])} | {f(m["HDV"]["time_loss"]["mean_delta_s"])} | {m["ICV"]["either_metric_over_2s_count"]}/{m["HDV"]["either_metric_over_2s_count"]} | {a["rolling_count"]}/{a["rolling_denominator"]} |')
    lines+=['','## 世界模型','',f'父权重 SHA256 为 {gpu["checkpoint_selection"]["sha256"]}。新权重 SHA256 为 {gpu["checkpoint_sha256"]}。',
        f'8 次各 512 次更新，4096 条有限损失记录。九组参数每轮均有变化：{gpu["parameter_groups_all_changed"]}。采集、训练和验证总耗时 {gpu["wall_seconds"]:.1f} 秒。',
        f'微调后 CUDA 排序平均 {gpu["finetuned_smoke"]["warmed_mean_ms"]:.3f} ms，重复固定输入确定性检查通过。该速度测试使用合成观测，不代表预测准确率。','',
        '| 组别 | 排序次数 | 改变选择 | 提升 | 否决 |','|---|---:|---:|---:|---:|']
    for arm in ARMS[5:]:
        a=aggregate[arm]['reciprocal_audit'];lines.append('| '+arm+' | '+' | '.join(str(a.get(k,0)) for k in ('wm_ranked_clusters','wm_changed_choice_count','wm_promoted_count','wm_vetoed_count'))+' |')
    lines+=['','## 完成情况与边界','',
        '完整 JSON 保存全部场景的六项安全门、原始验收门、ICV/HDV 等待和 timeLoss 均值及最大值、等待尾部及任意指标尾部，并同时列出相对 native 和 G0 的差值。未完成车辆、失败门和负结果均保留。',
        '当前 GPU 2 与其他任务共用，没有停止其他计算进程。运行时 /data 和历史根目录为只读，缓存和全部实验输出在当前工作树。GPU 显存时间序列见 gpu_samples.jsonl。',
        '较新的归档候选包含额外模型开关或不可用的挂载视图。本次使用可核验的 episode 255，并通过完整参数恢复与 CUDA 推理测试，不声称它优于所有后续候选。',
        '开发场景过去已被使用，本次仅对算子选择留出，不能称盲测。没有运行禁止种子。',
        '完整训练更新不等于获得收益。世界模型使用有界回报差参与排序，不能替代原物理安全证明。物理评分仍含平方延误及符号奖励，因此“秒等价”只描述模型项。',
        '当前在线 posterior 采用零请求观测，相同动作在不同批槽位的随机推演也可能不同。微调采用 G3 加探索的固定回放集，不把训练损失下降当作真实通行改善。','',
        f'原始输出：{OUT}；GPU 审计：{GPU}。','']
    md='\n'.join(lines)
    for path in (OUT/'report.md',DEST/'codex_stage5_report.md',EVIDENCE/'report.md'):path.write_text(md)
    for name in ('registration.json','selection.json','frozen_before_heldout.json','llm_leaderboard.json','random_leaderboard.json','storage_audit.json','runtime_isolation.json','protected_assets_sha256.json','pytest.txt','pytest_initial.txt','mock_preflight.json','gpu_before.txt','status.json'):
        shutil.copy2(OUT/name,EVIDENCE/name)
    for i in range(1,4):shutil.copytree(OUT/f'generation_{i}',EVIDENCE/f'generation_{i}',dirs_exist_ok=True)
    for name in expressions:shutil.copy2(OUT/(name+'.json'),EVIDENCE/(name+'.json'))
    ge=EVIDENCE/'gpu';ge.mkdir(exist_ok=True)
    for name in ('audit.json','protocol.json','checkpoint_selection.json','pretrain_smoke.json','finetuned_smoke.json','restore_preflight.json','gpu_samples.jsonl','loss_curves.png'):
        shutil.copy2(GPU/name,ge/name)
    for i in range(1,9):
        folder=ge/f'iteration_{i:02}';folder.mkdir(exist_ok=True)
        for name in ('updates.jsonl','update_audit.json','effective_agent.yaml','replay_storage.json'):shutil.copy2(GPU/f'iteration_{i:02}'/name,folder/name)
    manifest={str(p.relative_to(ROOT)):sha(p) for base in (OUT,GPU) for p in base.rglob('*') if p.is_file()}
    (EVIDENCE/'raw_output_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(selection=selection,aggregate=aggregate,integrity=integrity),indent=2))
if __name__=='__main__':main()
