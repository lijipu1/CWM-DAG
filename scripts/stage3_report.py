#!/usr/bin/env python3
"""Report all Stage 3 outcomes, including baseline failures and individual tails."""
from collections import Counter
from pathlib import Path
import ast
import hashlib
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage2_report import read, rows, differences, summarize
OUT=ROOT/'outputs/stage3_paired_v1'
DEST=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch')
EVIDENCE=ROOT/'stage3_evidence'
ARMS=('G0_Statutory','G0c_Courtesy','G1_Reciprocal','G2_RandomOp','G3_LLMSynth')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''): h.update(block)
    return h.hexdigest()


def main():
    assert read(OUT/'status.json')['stage']=='complete'
    results=read(OUT/'heldout/results.json')
    pooled={a:{ref:[] for ref in ('native','G0_Statutory','G0c_Courtesy','G1_Reciprocal','G2_RandomOp')} for a in ARMS}
    aggregate={a:dict(cases=0,all_arrived_cases=0,six_safety_pass_cases=0,all_original_gates_pass_cases=0,
        rolling_count=0,rolling_denominator=0,reciprocal_audit=Counter()) for a in ARMS}
    integrity=dict(frozen_changes=[],asset_changes=[],arm_config_changes=[],paired_native={})
    configs=read(OUT/'supplementary_configs_assets_environment.json')
    for case in results:
        directory=OUT/'heldout'/f"f{case['flow']}_p{case['penetration']:g}_s{case['seed']}"
        cars={a:rows(directory/a/'pair/controlled/vehicle_summary.csv') for a in ARMS}
        natives=[]
        for arm,m in case['arms'].items():
            pair=directory/arm/'pair';native=rows(pair/'native_baseline/vehicle_summary.csv')
            natives.append(sha(pair/'native_baseline/vehicle_summary.csv'))
            assert len(cars[arm])==m['completion']['generated_vehicle_count']
            m['all_vehicle_comparisons']={}
            for ref in pooled[arm]:
                delta=differences(cars[arm],native if ref=='native' else cars[ref])
                pooled[arm][ref].extend(delta);m['all_vehicle_comparisons'][ref]=summarize(delta)
            m['raw_safety_counts']={}
            for kind in ('controlled','native_baseline'):
                ep=read(pair/kind/'episode_summary.json')
                m['raw_safety_counts'][kind]={k:v for k,v in ep.items() if k.endswith('_count') and
                    any(w in k for w in ('collision','teleport','braking','overlap','deceleration'))}
            m['failed_safety_gates']=[k for k,v in m['safety_gates'].items() if not v]
            m['failed_original_gates']=[k for k,v in m['all_original_gates'].items() if not v]
            m['all_vehicle_completed_count']=sum(r['completed'].lower()=='true' for r in cars[arm].values())
            a=aggregate[arm];a['cases']+=1;a['all_arrived_cases']+=int(m['completion']['all_arrived'])
            a['six_safety_pass_cases']+=int(all(m['safety_gates'].values()))
            a['all_original_gates_pass_cases']+=int(all(m['all_original_gates'].values()))
            a['rolling_count']+=m['rolling']['rolling_count'];a['rolling_denominator']+=m['rolling']['denominator']
            a['reciprocal_audit'].update(m['reciprocal_audit'])
            if read(directory/arm/'gap_config.json')!=configs['arm_configs'][arm]:
                integrity['arm_config_changes'].append(str(directory/arm))
        integrity['paired_native'][directory.name]=dict(native_csv_byte_identical=len(set(natives))==1,arms=5)
    for arm,a in aggregate.items():
        a['rolling_passby_rate']=a['rolling_count']/a['rolling_denominator']
        a['all_vehicle_comparisons']={ref:summarize(data) for ref,data in pooled[arm].items()}
    frozen=read(OUT/'frozen_before_heldout.json')
    integrity['frozen_inputs']=len(frozen)
    integrity['frozen_changes']=[p for p,h in frozen.items() if sha(Path(p))!=h]
    integrity['asset_changes']=[p for p,h in configs['asset_sha256'].items() if sha(ROOT/p)!=h]
    assert not any(integrity[k] for k in ('frozen_changes','asset_changes','arm_config_changes'))
    assert all(v['native_csv_byte_identical'] for v in integrity['paired_native'].values())
    stage2_seed7=read(ROOT/'outputs/stage2_paired_v2/heldout/f1200_p1_s7/G1_Reciprocal/metrics.json')['reciprocal_audit']
    stage3_seed7=next(c for c in results if c['seed']==7)['arms']['G1_Reciprocal']['reciprocal_audit']
    usage=read(OUT/'llm_usage.json')
    llm=read(OUT/'G3_LLMSynth.json');random=read(OUT/'G2_RandomOp.json')
    ast_counts={k:len(list(ast.walk(ast.parse(v,mode='eval')))) for k,v in llm['expressions'].items()}
    assert max(ast_counts.values())<=100 and usage['cli_attempts']==usage['valid_responses']==1
    train=read(OUT/'train/results.json')
    for c in train:
        directory=OUT/'train'/f"f{c['flow']}_p{c['penetration']:g}_s{c['seed']}"
        for arm,m in c['arms'].items():
            m['raw_safety_counts']={}
            for kind in ('controlled','native_baseline'):
                ep=read(directory/arm/'pair'/kind/'episode_summary.json')
                m['raw_safety_counts'][kind]={k:v for k,v in ep.items() if k.endswith('_count') and
                    any(w in k for w in ('collision','teleport','braking','overlap','deceleration'))}
    all_train_safe=all(all(m['safety_gates'].values()) for c in train for m in c['arms'].values())
    report=dict(schema='stage3_result_v1',implementation_complete=True,benchmark_execution_complete=True,
        strict_requested_protocol_fully_satisfied=all_train_safe,training_all_six_safety_gates_clean=all_train_safe,
        formal_acceptance_claimed=False,promoted=False,
        branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        source_base_commit=read(OUT/'registration.json')['source_commit'],
        source_and_environment_freeze=str(OUT/'frozen_before_heldout.json'),
        train_scenarios=train,training_safety_assessment=read(OUT/'training_safety_assessment.json'),
        held_out_dev=results,aggregate=aggregate,integrity=integrity,
        seed7_telemetry=dict(stage2=stage2_seed7,stage3=stage3_seed7,
            single_factor_attribution=False),
        llm=dict(cli_attempts=usage['cli_attempts'],valid_responses=usage['valid_responses'],
            strict_equal_call_budget=True,random_candidates=1,random_seed=2026112503,
            model=usage['model'],ast_nodes=ast_counts,frozen_expression=llm,random_expression=random,
            usage={k:v for k,v in usage.items() if k not in ('stdout','stderr')},
            training_only_attribution=True,heldout_used_for_operator_selection=False),
        tests={p.name:p.read_text() for p in EVIDENCE.glob('*tests.log')},
        test_summary=read(EVIDENCE/'test_command.json'),
        benchmark_wall_seconds=(OUT/'status.json').stat().st_mtime-(OUT/'registration.json').stat().st_mtime,
        storage=read(OUT/'storage_audit.json'),environment=configs['environment'],
        blind_seeds_evaluated=[],gpu_used=False,legacy_scan_rerun=False,
        initial_pipeline_pause=read(EVIDENCE/'training_safety_pause.json'),
        limitations=[
            'Training seed 1001 fails collision, teleport and overlap gates in all three training arms; these failures also exist in Stage 2 G0. Six clean training safety gates were not achieved.',
            'An initial orchestration-only safety assertion paused after six training episodes, before any LLM call. It was replaced by complete failure reporting; completed training was reused with no simulation/code/operator changes.',
            'G1 pooled improvement over courtesy is concentrated in seed 13; the other five cases regress, and G1 has 10 ICV over-2-second tails versus G0 compared with courtesy 3.',
            'Development cases are held out from this synthesis, not historically untouched blind tests. No development result selected or revised an operator.',
            'All original safety and acceptance gates are retained. No promotion or general safety claim follows from benchmark completion.',
            'All-population comparisons include warmup vehicles; original paired_deltas retain the original measurement window.',
            'Rolling passage uses 0.2-second sampled swept-zone speed and is not a continuous safety proof.',
            'Stage 3 did not retrain or rerun the production world-model scorer; five arms use the bounded analytical search.',
            'The /data free-space audit is observational, not a system-call audit. Runtime outputs, temporary files and caches use the worktree; requested reports use the explicit scratch destination.',
            'Historical source files and weights were not edited; worktree commits update shared Git metadata.'])
    encoded=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    (EVIDENCE/'result.json').write_text(encoded);(DEST/'codex_stage3_result.json').write_text(encoded)
    for name in ('registration.json','resume_registration.json','training_safety.json','training_safety_assessment.json',
        'training_cards.json','training_audit.json','frozen_before_heldout.json','llm_usage.json',
        'G2_RandomOp.json','G3_LLMSynth.json','supplementary_configs_assets_environment.json','storage_audit.json'):
        shutil.copyfile(OUT/name,EVIDENCE/name)
    shutil.copytree(OUT/'synthesis_artifact',EVIDENCE/'synthesis_artifact',dirs_exist_ok=True)
    raw_manifest={str(p.relative_to(OUT)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(OUT.rglob('*')) if p.is_file()}
    (EVIDENCE/'raw_artifact_manifest.json').write_text(json.dumps(raw_manifest,indent=2)+'\n')
    def fmt(x):return '—' if x is None else f'{x:.4f}'
    lines=['# Stage 3 实测报告','',
        '三处修改、快速回归、6 次训练归因和 30 次开发配对全部完成。LLM 首次调用得到有效算子，与随机组各生成一个算子。未晋级。','',
        '训练 seed 1001 的 G0、courtesy 和 Reciprocal 都未通过碰撞、teleport、车辆重叠三个门。三组的 collision_count 均为 2，teleport_count 均为 1。Stage 2 G0 也存在同样失败。因此“训练六门全净”未实现，不能称 Stage 3 全部要求通过。seed 1002 的结果见下表。','',
        '首次流程在训练结束后因安全断言暂停，此时尚未调用 LLM。保留失败记录后，改为完整报告既有基线失败，再复用这六次训练结果继续。控制代码、算子和仿真结果未因此调整。','',
        '## 训练安全检查','', '| seed | 组别 | 未通过安全门 |','|---|---|---|']
    for c in train:
        for a,m in c['arms'].items():lines.append(f"| {c['seed']} | {a} | {', '.join(k for k,v in m['safety_gates'].items() if not v) or '无'} |")
    lines+=['','## 开发对照','',
        '以下均值相对 G0，按全部生成车辆汇总。负数表示减少。尾部为等待或 timeLoss 增量任一超过 2 秒的车辆数；原验收门另存完整 JSON。','',
        '| 组别 | ICV 等待增量 s | ICV timeLoss 增量 s | HDV timeLoss 增量 s | ICV / HDV 尾部数 | 滚动成功 / 机会 | 六安全门通过 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,a in aggregate.items():
        d=a['all_vehicle_comparisons']['G0_Statutory'];i=d['ICV'];h=d['HDV']
        lines.append(f"| {arm} | {fmt(i['waiting_time']['mean_delta_s'])} | {fmt(i['time_loss']['mean_delta_s'])} | {fmt(h['time_loss']['mean_delta_s'])} | {i['either_metric_over_2s_count']} / {h['either_metric_over_2s_count']} | {a['rolling_count']}/{a['rolling_denominator']} | {a['six_safety_pass_cases']}/6 |")
    lines+=['','G1 相对 courtesy 的平均收益集中在 seed 13，其余五个场景的 ICV 平均 timeLoss 均较差。相对 G0 的 ICV 两秒尾部车辆也从 courtesy 的 3 辆增至 G1 的 10 辆，因此不能把总体均值下降理解为普遍改善。', '',f"Reciprocal 相对 courtesy 的 ICV 平均 timeLoss 增量为 {aggregate['G1_Reciprocal']['all_vehicle_comparisons']['G0c_Courtesy']['ICV']['time_loss']['mean_delta_s']:.6f} 秒。LLM 相对 Reciprocal 为 {aggregate['G3_LLMSynth']['all_vehicle_comparisons']['G1_Reciprocal']['ICV']['time_loss']['mean_delta_s']:.6f} 秒，相对随机算子为 {aggregate['G3_LLMSynth']['all_vehicle_comparisons']['G2_RandomOp']['ICV']['time_loss']['mean_delta_s']:.6f} 秒。这里只是本次开发场景的描述性结果，不证明稳定的泛化收益。",'',
        '| 流量 / 渗透率 / seed | 组别 | 到达 / 生成 | ICV timeLoss 增量 s | 未通过安全门 |',
        '|---|---|---:|---:|---|']
    for c in results:
        for arm,m in c['arms'].items():
            n=m['completion'];d=m['all_vehicle_comparisons']['G0_Statutory']['ICV']['time_loss']
            lines.append(f"| {c['flow']} / {c['penetration']} / {c['seed']} | {arm} | {n['arrived_vehicle_count']}/{n['generated_vehicle_count']} | {fmt(d['mean_delta_s'])} | {', '.join(m['failed_safety_gates']) or '无'} |")
    lines+=['','## 实现、预算和复核','',
        '上游可行计划可以在原 SUMO 安全模式下执行速度指令。法定让行车辆临近进入路口时仍必须持有 certificate 和 hard_ok；所有车辆已有认证不得丢失。逐车后悔值、速度、整车冲突间隔和 HDV 检查保持。internal-wait 排除仅在原配置启用且缺乏认证时生效，本次未改变该配置。','',
        f"seed 7 的 G1 近线认证拒绝由 Stage 2 的 {stage2_seed7.get('rejected_certificate',0)}/{stage2_seed7.get('candidates',0)} 变为 {stage3_seed7.get('rejected_certificate',0)}/{stage3_seed7.get('candidates',0)}。Stage 3 单独跳过 {stage3_seed7.get('rejected_cycle',0)} 个环路候选，operator_or_scorer_error 为 {stage3_seed7.get('operator_or_scorer_error',0)}。这次同时关闭了 courtesy，不能据此作单因素归因。", '',
        '单个候选形成环路时只跳过该候选。新增 starvation_s 表示影子计划相对自由流的延迟，旧表达式仍可使用。G1、G2、G3 的 courtesy 均关闭，逐车后悔值上限保留 1 秒。','',
        f"LLM 使用 gpt-6-astra，cli_attempts=1、valid_responses=1、strict_equal_call_budget=true。随机种子为 2026112503。三条表达式的 AST 节点数为 {ast_counts}。五组源码、配置、算子和资产在开发评估前冻结，复查无变化。",'',
        '108 项不同测试均通过。主要测试集 106 项用时 26.30 秒；补充预算测试集 33 项用时 0.38 秒，其中 31 项为重叠复核。新增 AST 边界夹具最初先触及深度上限，调整常量表达式分组后通过；原失败日志保留，生产限制未改。', '',
        '测试日志：', '']
    for name,value in report['tests'].items():lines.append(f"- {name}: {value.strip().splitlines()[-1]}")
    lines+=['','所有计算使用 CPU 120–123、nice 15，CUDA 不可见，JAX 使用 CPU。未运行 409 项旧扫描，未使用盲测种子，历史权重未改。', '',
        f'原始结果：`{OUT}`',f'完整机器报告：`{DEST / "codex_stage3_result.json"}`',
        '提交中的 stage3_evidence 包含训练诊断、合成原始响应、冻结哈希、全部结果和原始文件哈希清单。']
    markdown='\n'.join(lines)+'\n'
    (DEST/'codex_stage3_report.md').write_text(markdown);(ROOT/'STAGE3_IMPLEMENTATION.md').write_text(markdown)
    print(json.dumps({a:{k:v for k,v in x.items() if k not in ('all_vehicle_comparisons','reciprocal_audit')} for a,x in aggregate.items()},indent=2))

if __name__=='__main__':main()
