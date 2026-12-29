#!/usr/bin/env python3
"""Assemble complete Stage 2 evidence without changing acceptance criteria."""
from __future__ import annotations
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/stage2_paired_v2'
DEST=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch')
ARMS=('G0_Statutory','G0c_Courtesy','G1_Reciprocal','G2_RandomOp','G3_LLMSynth')


def read(path): return json.loads(path.read_text())
def rows(path):
    with path.open() as stream: return {r['vehicle_id']:r for r in csv.DictReader(stream)}
def differences(candidate,reference):
    if candidate.keys()!=reference.keys(): raise ValueError('Missing vehicle in comparison')
    return [dict(vehicle_type=r['vehicle_type'],**{m:float(r[m])-float(reference[k][m])
           for m in ('waiting_time','time_loss')}) for k,r in candidate.items()]
def summarize(records):
    result={}
    for kind in ('ICV','HDV'):
        group=[r for r in records if r['vehicle_type']==kind]
        result[kind]={'count':len(group)}
        for metric in ('waiting_time','time_loss'):
            values=[r[metric] for r in group]
            result[kind][metric]={'mean_delta_s':sum(values)/len(values) if values else None,
                'max_delta_s':max(values) if values else None,'individual_over_2s_count':sum(v>2 for v in values)}
        result[kind]['either_metric_over_2s_count']=sum(max(r['waiting_time'],r['time_loss'])>2 for r in group)
    return result


def main():
    status=read(OUT/'status.json');assert status['stage']=='complete'
    results=read(OUT/'heldout/results.json')
    pooled={arm:{ref:[] for ref in ('native','G0_Statutory','G0c_Courtesy','G1_Reciprocal')} for arm in ARMS}
    aggregate={arm:dict(cases=0,all_arrived_cases=0,six_safety_pass_cases=0,all_original_gates_pass_cases=0,
                       rolling_count=0,rolling_denominator=0,reciprocal_audit=Counter()) for arm in ARMS}
    for case in results:
        directory=OUT/'heldout'/f"f{case['flow']}_p{case['penetration']:g}_s{case['seed']}"
        controlled={arm:rows(directory/arm/'pair/controlled/vehicle_summary.csv') for arm in ARMS}
        for arm,metrics in case['arms'].items():
            candidate=controlled[arm]
            assert len(candidate)==metrics['completion']['generated_vehicle_count']
            native=rows(directory/arm/'pair/native_baseline/vehicle_summary.csv')
            metrics['all_vehicle_native_deltas']=summarize(differences(candidate,native))
            metrics['all_vehicle_comparisons']={}
            for ref in pooled[arm]:
                delta=differences(candidate,native if ref=='native' else controlled[ref])
                pooled[arm][ref].extend(delta)
                metrics['all_vehicle_comparisons'][ref]=summarize(delta)
            metrics['measurement_window_paired_count']=sum(x['count'] for x in metrics['paired_deltas'].values())
            metrics['raw_safety_counts']={}
            for kind in ('controlled','native_baseline'):
                episode=read(directory/arm/'pair'/kind/'episode_summary.json')
                metrics['raw_safety_counts'][kind]={k:v for k,v in episode.items() if k.endswith('_count')
                    and any(word in k for word in ('collision','teleport','braking','overlap','deceleration'))}
            metrics['all_vehicle_count']=len(candidate)
            metrics['all_vehicle_completed_count']=sum(r['completed'].lower()=='true' for r in candidate.values())
            metrics['failed_safety_gates']=[k for k,v in metrics['safety_gates'].items() if not v]
            metrics['failed_original_gates']=[k for k,v in metrics['all_original_gates'].items() if not v]
            a=aggregate[arm];a['cases']+=1;a['all_arrived_cases']+=int(metrics['completion']['all_arrived'])
            a['six_safety_pass_cases']+=int(all(metrics['safety_gates'].values()))
            a['all_original_gates_pass_cases']+=int(all(metrics['all_original_gates'].values()))
            a['rolling_count']+=metrics['rolling']['rolling_count'];a['rolling_denominator']+=metrics['rolling']['denominator']
            a['reciprocal_audit'].update(metrics['reciprocal_audit'])
    for arm,a in aggregate.items():
        a['rolling_passby_rate']=a['rolling_count']/a['rolling_denominator'] if a['rolling_denominator'] else None
        a['all_vehicle_comparisons']={ref:summarize(records) for ref,records in pooled[arm].items()}
    frozen=read(OUT/'frozen_before_heldout.json')
    mismatches=[p for p,sha in frozen.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=sha]
    supplemental=read(OUT/'supplementary_configs_assets_environment.json')
    config_mismatches=[]
    for case in results:
        directory=OUT/'heldout'/f"f{case['flow']}_p{case['penetration']:g}_s{case['seed']}"
        for arm in ARMS:
            if read(directory/arm/'gap_config.json')!=supplemental['arm_configs'][arm]:
                config_mismatches.append(str(directory/arm))
    asset_mismatches=[p for p,sha in supplemental['asset_sha256'].items()
                      if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=sha]
    tests={p.name:p.read_text()[-40000:] for p in (ROOT/'stage2_evidence').glob('*final*.log')}
    for name in ('posix_filesystem_retry.log','unrelated_failures.log'):
        tests[name]=(ROOT/'stage2_evidence'/name).read_text()[-12000:]
    broad=ROOT/'stage2_evidence/regression_suite.log'
    if broad.exists(): tests['regression_suite.log']=broad.read_text()[-40000:]
    report=dict(schema='stage2_result_v1',implementation_complete=True,benchmark_execution_complete=True,
        strict_requested_protocol_fully_satisfied=False,formal_acceptance_claimed=False,promoted=False,
        branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
        source_base_commit=read(OUT/'registration.json')['source_commit'],
        report_generated_at_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        train_scenarios=read(OUT/'train/results.json'),held_out_dev=results,aggregate=aggregate,
        operator_reuse=read(OUT/'operator_reuse.json'),
        superseded_benchmark=str(ROOT/'outputs/stage2_paired_v1'),
        semantic_correction='Priority bonus now receives the same geometric deficit as the split, rather than follower delay. Both operators unchanged; complete training and evaluation rerun.',
        test_scope=read(ROOT/'stage2_evidence/broad_scan_scope.json'),
        final_integrity=read(ROOT/'stage2_evidence/final_integrity.json'),
        focused_test_command=read(ROOT/'stage2_evidence/test_command.json'),
        frozen_source_config_operator_mismatches=mismatches,arm_config_mismatches=config_mismatches,
        supplementary_asset_mismatches=asset_mismatches,scorer=read(ROOT/'outputs/stage2_scorer/verification.json'),
        storage=read(OUT/'storage_audit.json'),first_storage=read(ROOT/'stage2_evidence/first_attempt_storage.json'),
        llm=dict(valid_operators_evaluated=1,random_operators_evaluated=1,cli_attempts=3,
            transport_failures=1,ast_rejected_responses=1,valid_responses=1,strict_equal_call_budget=False,
            model='gpt-6-astra',training_only_attribution=True,heldout_used_for_operator_selection=False,
            frozen_expression=read(OUT/'G3_LLMSynth.json'),random_expression=read(OUT/'G2_RandomOp.json'),
            usage={k:v for k,v in read(OUT/'llm_usage.json').items() if k not in ('stdout','stderr')}),
        blind_seeds_evaluated=[],gpu_used=False,tests=tests,
        limitations=[
            'The first AST-rejected raw response was not retained by the initial helper; its exception log is preserved. Subsequent calls save raw responses before validation.',
            'One transport failure and one AST rejection preceded the accepted LLM operator; not strict equal synthesis-call budget.',
            'After the first development run, a static interface review corrected the bonus input semantics. Operators were not changed; a full second matrix and identical training attribution are retained. This is not an untouched single-shot evaluation.',
            'Full repository pytest was stopped before its legacy integration launcher reached forbidden seed 42; only seed 7 and 13 directories existed.',
            'The broad safe regression result and focused Stage 2 regression result are reported separately; no claim that all repository tests pass.',
            'Native paired evaluator deltas use its original measurement window. Additional full-population deltas include warmup vehicles and preserve every generated vehicle.',
            'Development scenarios are held out from this operator synthesis, not historically untouched blind tests.',
            'Rolling passage is a 0.2-second sampled swept-zone metric, not a continuous-time safety proof.',
            'Production scorer timing is separate from the five control arms; no world-model ranking benefit is established.',
            'Unchanged /data free space is observational evidence; it alone does not prove process-level zero writes. Temp/cache/output paths are worktree-local.',
            'Git worktree commits update the shared Git metadata; historical source files and weights were not edited.'])
    DEST.mkdir(parents=True,exist_ok=True)
    encoded=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    (DEST/'codex_stage2_result.json').write_text(encoded)
    (ROOT/'stage2_evidence/result.json').write_text(encoded)
    def fmt(x):return '—' if x is None else f'{x:.4f}'
    lines=['# Stage 2 实测报告','',
        '已完成控制器修正、真实 LLM 算子合成、30 组留出配对仿真和生产 Dreamer 检查点 CPU 评分验证。未晋级，也不宣称全部验收通过。',
        '', '本次有协议偏差。LLM 经一次网络失败、一次 AST 复杂度拒绝后，第三次调用得到一个有效算子。随机组只生成一个算子。因此有效候选数量相同，但调用预算不相等，不能据此声称严格等预算的 LLM 优势。',
        '', '全仓 pytest 中的旧集成测试会自动运行含 seed 42 的历史矩阵，已在 seed 13 阶段停止。未运行禁用种子。相关回归与较广回归的结果分别保留，不将全仓测试写成全部通过。',
        '', f"Reciprocal 相对单边 courtesy 的 ICV 平均 timeLoss 增量为 {aggregate['G1_Reciprocal']['all_vehicle_comparisons']['G0c_Courtesy']['ICV']['time_loss']['mean_delta_s']:.6f} 秒。LLM 相对解析 Reciprocal 的增量为 {aggregate['G3_LLMSynth']['all_vehicle_comparisons']['G1_Reciprocal']['ICV']['time_loss']['mean_delta_s']:.6f} 秒。负数表示减少。各组滚动通行与尾部情况见下表，均值的小变化不能单独证明可靠的额外收益。",
        '', '首次矩阵之后，静态复核发现 priority bonus 的 gap 参数仍接旧的排队延误。已改为与分配函数相同的几何冲突缺口，并重跑全部训练归因和 30 组开发配对。两份算子保持原字节，训练卡片和拒绝统计完全一致，未再次请求 LLM。首次矩阵保留在 stage2_paired_v1，最终结果使用 stage2_paired_v2。这是开发期间的接口修正，不能冒充一次性未接触的盲评。',
        '', '## 留出开发结果','',
        '下表使用全部生成车辆，相对 G0 的平均等待与 timeLoss 增量。负值表示减少。尾部为等待或 timeLoss 任一增量超过 2 秒的车辆数。原测量窗结果和所有原门槛另存 JSON。','',
        '| 组别 | ICV 等待增量 s | ICV timeLoss 增量 s | HDV timeLoss 增量 s | ICV / HDV 尾部数 | 滚动通行率 | 六安全门通过场景 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,a in aggregate.items():
        d=a['all_vehicle_comparisons']['G0_Statutory'];icv=d['ICV'];hdv=d['HDV']
        lines.append(f"| {arm} | {fmt(icv['waiting_time']['mean_delta_s'])} | {fmt(icv['time_loss']['mean_delta_s'])} | {fmt(hdv['time_loss']['mean_delta_s'])} | {icv['either_metric_over_2s_count']} / {hdv['either_metric_over_2s_count']} | {a['rolling_count']}/{a['rolling_denominator']} | {a['six_safety_pass_cases']}/6 |")
    lines+=['','逐场景结果如下。安全失败与未完成车辆均保留。','',
        '| 流量 / 渗透率 / seed | 组别 | 到达 / 生成 | ICV timeLoss 对 G0 s | HDV timeLoss 对 G0 s | 滚动成功 / 机会 | 未过安全门 |',
        '|---|---|---:|---:|---:|---:|---|']
    for case in results:
        for arm,m in case['arms'].items():
            d=m['all_vehicle_comparisons']['G0_Statutory'];c=m['completion'];r=m['rolling']
            lines.append(f"| {case['flow']} / {case['penetration']} / {case['seed']} | {arm} | {c['arrived_vehicle_count']}/{c['generated_vehicle_count']} | {fmt(d['ICV']['time_loss']['mean_delta_s'])} | {fmt(d['HDV']['time_loss']['mean_delta_s'])} | {r['rolling_count']}/{r['denominator']} | {', '.join(m['failed_safety_gates']) or '无'} |")
    scorer=report['scorer']
    lines+=['','## 实现与验证','',
        '冲突缺口按完整车身清空共享冲突区所需的时间计算，保留保守加速度和 PET。让行上限按本次新增延误检查，同时保留所有车辆相对影子计划的原后悔值上限。配对与提前目标跨帧保留，每帧重新验证，失败就撤销。活跃参与车辆不再因可选 hand-back 中途退出，强制安全处理保持。',
        '', '新增回归包括真实反向配对、13 个连续运动学帧及实际承诺边界、上游延误、撤销与到达清理、可选交还保护、匿名化和 CLI 隔离。关闭功能后的规划、配置、连续八帧日志和执行命令逐字节一致。',
        '', f"生产检查点 SHA256 `{scorer['checkpoint_sha256']}` 与归档清单一致。使用训练种子 1019 的记录观测重建后验，4 候选、8 步、60 批预热评分平均 {scorer.get('warmed_mean_ms',0):.3f} ms，中位 {scorer.get('warmed_median_ms',0):.3f} ms，P95 {scorer.get('warmed_p95_ms',0):.3f} ms。重复输出逐位一致。初次构建漏设生产 float32 计算类型的失败记录保留；修正初始化后验证通过，权重未更新。",
        '', '所有仿真与评分进程限制在 CPU 120–123、nice 15，CUDA 不可见，JAX 使用 CPU。临时文件与缓存均指向工作树 `.runtime_tmp`。工作树 50 GiB、根卷 5 GiB 容量保护有效。`/data` 仅作只读输入，其运行前后剩余空间见 JSON，不能把空间值相等单独当作系统调用级写入证明。',
        '', '## 测试记录','']
    lines += ['本次修改、安全保护和修复夹具的完整针对性测试为 103 项全部通过。另有 49 项文件系统相关测试在内存盘复核通过。额外的旧世界模型梯度扫描中断，原失败与修复复测分开记录，不宣称全仓通过。', '']
    for name,content in tests.items():
        tail=content.strip().splitlines()[-1] if content.strip() else '运行日志为空'
        lines.append(f'- `{name}`：{tail}')
    lines+=['','## 复核入口','',f'- 完整机器报告 `{DEST / "codex_stage2_result.json"}`',
        f'- 仿真原始记录 `{OUT}`',f'- 生产评分记录 `{ROOT / "outputs/stage2_scorer/verification.json"}`',
        f'- 冻结源码、配置、算子哈希 `{OUT / "frozen_before_heldout.json"}`',
        '', '逐车 ICV/HDV 均值、最大等待与 timeLoss 增量、分别及合并的 2 秒尾部数、全部安全门、原验收门、reciprocal 审计和滚动分母都包含在机器报告中。历史权重与默认控制版本未替换。']
    markdown='\n'.join(lines)+'\n'
    (DEST/'codex_stage2_report.md').write_text(markdown)
    (ROOT/'STAGE2_IMPLEMENTATION.md').write_text(markdown)
    print(json.dumps(aggregate,indent=2))

if __name__=='__main__':main()
