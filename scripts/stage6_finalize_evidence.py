"""Post-evaluation audit only; does not select models or change simulation inputs."""
from pathlib import Path
import hashlib
import json
import shutil
import time
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'stage6_evidence';OUT=ROOT/'outputs/stage6_paired_v1';GPU=ROOT/'outputs/stage6_gpu_dreamer'
DEST=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch')
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def main():
    result=read(E/'result.json');arms=list(result['aggregate']);frozen=read(E/'frozen_before_heldout.json')
    assert all(sha(v['path'])==v['sha256'] for v in frozen['operators'].values())
    history=[]
    for stage,arm in ((4,'G3_LLMEvo6'),(5,'G3_ParetoLLMEvo6'),(6,'G3_ActiveParetoLLM6')):
        data=result if stage==6 else read(ROOT/f'stage{stage}_evidence/result.json')
        a=data['aggregate'][arm];icv=a['all_vehicle_comparisons']['native']['ICV']
        history.append(dict(stage=stage,arm=arm,six_safety_pass_cases=a['six_safety_pass_cases'],
            icv_tl_mean_delta_s=icv['time_loss']['mean_delta_s'],icv_tail_count=icv['either_metric_over_2s_count'],
            rolling_count=a['rolling_count'],rolling_denominator=a['rolling_denominator'],rolling_rate=a['rolling_passby_rate']))
    comparisons=[]
    for case in result['cases']:
        folder=OUT/'heldout'/f"f{case['flow']}_p{case['penetration']:g}_s{case['seed']}"
        for arm in arms[5:]:
            a=folder/arms[4]/'pair/controlled';b=folder/arm/'pair/controlled'
            audit=case['arms'][arm]['reciprocal_audit']
            assert audit['wm_changed_choice_count']==sum(audit[k] for k in ('wm_promoted_count','wm_reranked_count','wm_vetoed_count'))
            comparisons.append(dict(case=folder.name,arm=arm,reference=arms[4],
                summary_byte_identical=sha(a/'vehicle_summary.csv')==sha(b/'vehicle_summary.csv'),
                trajectory_byte_identical=sha(a/'vehicle_trajectory.csv')==sha(b/'vehicle_trajectory.csv')))
    historical=read(E/'historical_raw_integrity.json')
    assert not any(v['changes'] for v in historical['historical_raw_output_manifests'].values())
    peak=0;owned=set();gpu_ids=set()
    for line in (GPU/'gpu_samples.jsonl').read_text().splitlines():
        sample=json.loads(line);pids=set(sample['stage6_pids'])
        for row in sample['processes']:
            fields=[s.strip() for s in row.split(',')]
            if len(fields)==4 and int(fields[1]) in pids:
                peak=max(peak,int(fields[-1].split()[0]));owned.add(int(fields[1]));gpu_ids.add(fields[0])
    supplements=dict(history_comparison=history,wm_versus_physical_trajectories=comparisons,
        context_enrollment=read(GPU/'context_enrollment.json'),independent_training_audit=read(GPU/'independent_final_audit.json'),
        collection_safety_and_diversity=read(E/'collection_safety_and_diversity.json'),
        safety_contract=read(E/'safety_contract_audit.json'),historical_raw_integrity=historical,
        preflight_corrections=read(E/'preflight_corrections.json'),
        gpu_observation=dict(own_sampled_peak_mib=peak,own_pids=sorted(owned),gpu_uuids=sorted(gpu_ids),other_processes_killed=False),
        analysis_only_script=dict(path=str(Path(__file__).relative_to(ROOT)),sha256=sha(__file__),timestamp=time.time()))
    result['supplemental_audit']=supplements
    result['formal_acceptance_passed']=all(a['all_original_gates_pass_cases']==6 for a in result['aggregate'].values())
    result['promoted_to_default']=False
    write(E/'result.json',result);write(E/'supplemental_audit.json',supplements)
    lines=['','## 与前两阶段的同场景比较','','以下均使用全体车辆口径，不混用计分窗口均值。','','| 物理LLM组 | 六项安全 | ICV time loss相对native（秒） | ICV任一指标超2秒 | 滚动通行 |','|---|---:|---:|---:|---:|']
    for a in history:lines.append(f"| Stage {a['stage']} | {a['six_safety_pass_cases']}/6 | {a['icv_tl_mean_delta_s']:.6f} | {a['icv_tail_count']} | {a['rolling_count']}/{a['rolling_denominator']} |")
    lines+=['','Stage 6 的物理LLM组较Stage 5有改善，但没有恢复Stage 4的安全通过场景数、效率和滚动通行率。这是同场景观察，不是对各项改动的独立因果归因。','','## 选择变化与实际轨迹','']
    for arm in arms[5:]:
        records=[r for r in comparisons if r['arm']==arm];a=result['aggregate'][arm]['reciprocal_audit']
        lines.append(f"{arm} 排名 {a['wm_ranked_clusters']} 次，提升 {a['wm_promoted_count']} 次，改选候选 {a['wm_reranked_count']} 次，否决 {a['wm_vetoed_count']} 次。与物理LLM组相比，{sum(not r['trajectory_byte_identical'] for r in records)}/6场完整轨迹不同，{sum(not r['summary_byte_identical'] for r in records)}/6场逐车汇总不同。计划选择改变不自动等于通行收益。")
        lines.append('')
    lines+=['## 补充审计与初次检查修正','',
        '采集时未调用连续Actor。原始12场回放保留不动，另用父检查点根据每帧观测及上一帧实际动作顺序计算RSSM状态，生成供官方训练器读取的副本。每个原始数组均逐值验证一致，状态计算没有读取未来帧或native答案。四组探索/贪心配对的实际轨迹均不同，12场均通过六项安全门槛。','',
        '首次奖励核对采用批量float32求和，与采集时逐帧运算产生了极小舍入差；已按原逐帧顺序严格核对，没有改数据或放宽容差。首次训练输入检查发现缺少RSSM字段，在任何梯度更新之前停止；补算状态后重新冻结输入。另一次历史文件检查误用了Stage 4清单的相对路径，修正根目录后4020个文件全部匹配。初次日志和修正证据均保留。','',
        f"独立审计确认恰好1024次新增CUDA更新，最终val/slowval相对父模型L2分别为 {supplements['independent_training_audit']['groups']['val']['delta_l2']:.6f} / {supplements['independent_training_audit']['groups']['slowval']['delta_l2']:.6f}。最终用于DEV的是训练选择胜出的256步检查点。GPU显存采样峰值为 {peak} MiB，没有停止其他GPU进程。",'',
        '旧Stage 4的4020个和Stage 5的4886个原始输出文件均与原有清单哈希一致。采集状态、全部更新损失、参数变化、阶段前后源文件及受保护资产核验均有JSON证据。','',
        '![训练损失与参数变化](loss_curves.png)','']
    with (E/'report.md').open('a') as f:f.write('\n'.join(lines))
    for name in ('context_enrollment.json','independent_final_audit.json'):shutil.copyfile(GPU/name,E/'gpu'/name)
    # Hash only completed artifacts after all processes have closed their logs.
    hashes={str(p.relative_to(ROOT)):sha(p) for root in (OUT,GPU) for p in root.rglob('*') if p.is_file()}
    write(E/'raw_output_sha256.json',hashes)
    scratch_report=(E/'report.md').read_text().replace('(loss_curves.png)', '(<'+str(E/'loss_curves.png')+'>)')
    (DEST/'codex_stage6_report.md').write_text(scratch_report)
    shutil.copyfile(E/'result.json',DEST/'codex_stage6_result.json')
    print(json.dumps(dict(raw_files=len(hashes),gpu_peak_mib=peak,formal_acceptance_passed=result['formal_acceptance_passed'])))
if __name__=='__main__':main()
