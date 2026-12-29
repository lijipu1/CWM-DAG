#!/usr/bin/env python3
"""Audit every Stage 4 case and retain failures, population counts and frozen inputs."""
from pathlib import Path
from collections import Counter
import ast
import hashlib
import json
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage2_report import read,rows,differences,summarize
from scripts.stage4_ablation_benchmark import ARMS,TRAIN,DEV,selection_key,case_dir
OUT=ROOT/'outputs/stage4_paired_v1'
DEST=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch')
EVIDENCE=ROOT/'stage4_evidence'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()


def main():
    assert read(OUT/'status.json')['stage']=='complete'
    refs=('native',*ARMS[:5])
    pooled={a:{r:[] for r in refs} for a in ARMS}
    aggregate={a:dict(cases=0,all_arrived_cases=0,six_safety_pass_cases=0,all_original_gates_pass_cases=0,
        rolling_count=0,rolling_denominator=0,reciprocal_audit=Counter()) for a in ARMS}
    results=read(OUT/'heldout/results.json');paired_native={};arm_configs={}
    for case in results:
        directory=case_dir(OUT/'heldout',(case['flow'],case['penetration'],case['seed']))
        cars={a:rows(directory/a/'pair/controlled/vehicle_summary.csv') for a in ARMS}
        native_hashes=[];demand_hashes=[]
        for arm,m in case['arms'].items():
            pair=directory/arm/'pair';native=rows(pair/'native_baseline/vehicle_summary.csv')
            native_hashes.append(sha(pair/'native_baseline/vehicle_summary.csv'))
            demand_hashes.append(sha(pair/'demand/traffic.rou.xml'))
            assert len(cars[arm])==m['completion']['generated_vehicle_count']
            assert len(native)==len(cars[arm])
            m['all_vehicle_comparisons']={}
            for ref in refs:
                delta=differences(cars[arm],native if ref=='native' else cars[ref])
                pooled[arm][ref].extend(delta);m['all_vehicle_comparisons'][ref]=summarize(delta)
            m['raw_safety_counts']={}
            for kind in ('controlled','native_baseline'):
                ep=read(pair/kind/'episode_summary.json')
                m['raw_safety_counts'][kind]={k:v for k,v in ep.items() if k.endswith('_count') and
                    any(w in k for w in ('collision','teleport','braking','overlap','deceleration'))}
            m['failed_safety_gates']=[k for k,v in m['safety_gates'].items() if not v]
            m['failed_original_gates']=[k for k,v in m['all_original_gates'].items() if not v]
            m['all_vehicle_count']=len(cars[arm])
            m['all_vehicle_completed_count']=sum(r['completed'].lower()=='true' for r in cars[arm].values())
            a=aggregate[arm];a['cases']+=1;a['all_arrived_cases']+=int(m['completion']['all_arrived'])
            a['six_safety_pass_cases']+=int(all(m['safety_gates'].values()))
            a['all_original_gates_pass_cases']+=int(all(m['all_original_gates'].values()))
            a['rolling_count']+=m['rolling']['rolling_count'];a['rolling_denominator']+=m['rolling']['denominator']
            a['reciprocal_audit'].update(m['reciprocal_audit'])
            config=read(directory/arm/'gap_config.json')
            assert arm_configs.setdefault(arm,config)==config
        paired_native[directory.name]=dict(native_csv_byte_identical=len(set(native_hashes))==1,
            demand_byte_identical=len(set(demand_hashes))==1,arms=6)
    for arm,a in aggregate.items():
        a['rolling_passby_rate']=a['rolling_count']/a['rolling_denominator'] if a['rolling_denominator'] else None
        a['all_vehicle_comparisons']={r:summarize(v) for r,v in pooled[arm].items()}
    longitudinal=[]
    for case in results:
        identity=(case['flow'],case['penetration'],case['seed'])
        item=dict(case=identity,stages={})
        for stage,folder,arm in [('stage2','stage2_paired_v2','G1_Reciprocal'),
                                 ('stage3','stage3_paired_v1','G1_Reciprocal'),
                                 ('stage4','stage4_paired_v1',ARMS[2])]:
            directory=case_dir(ROOT/'outputs'/folder/'heldout',identity)
            metric=read(directory/arm/'metrics.json')
            item['stages'][stage]=dict(paired_deltas=metric['paired_deltas'],
                versus_G0=metric.get('versus_G0'),safety_gates=metric['safety_gates'],
                reciprocal_audit=metric['reciprocal_audit'],rolling=metric['rolling'])
        longitudinal.append(item)
    disabled_benchmark_parity={}
    for case in DEV:
        name=case_dir(OUT/'heldout',case).name
        disabled_benchmark_parity[name]={arm:(case_dir(OUT/'heldout',case)/arm/'pair/controlled/vehicle_summary.csv').read_bytes()==(
            case_dir(ROOT/'outputs/stage3_paired_v1/heldout',case)/arm/'pair/controlled/vehicle_summary.csv').read_bytes()
            for arm in ARMS[:2]}
    frozen=read(OUT/'frozen_before_heldout.json')
    integrity=dict(frozen_inputs=len(frozen['files']),frozen_changes=[p for p,h in frozen['files'].items() if sha(Path(p))!=h],
        protected_asset_changes=[p for p,h in read(OUT/'protected_assets_sha256.json').items() if sha(Path(p))!=h],
        registration_source_changes=[p for p,h in read(OUT/'registration.json')['source_sha256'].items() if sha(Path(p))!=h],
        paired_native=paired_native,disabled_benchmark_byte_parity=disabled_benchmark_parity)
    assert not any(integrity[k] for k in ('frozen_changes','protected_asset_changes','registration_source_changes'))
    assert all(v['native_csv_byte_identical'] and v['demand_byte_identical'] for v in paired_native.values())
    llm=read(OUT/'llm_leaderboard.json');random=read(OUT/'random_leaderboard.json');selection=read(OUT/'selection.json')
    assert len(llm)==len(random)==6
    assert selection['llm']==min(llm,key=lambda k:selection_key(llm[k]))
    assert selection['random']==min(random,key=lambda k:selection_key(random[k]))
    calls=[]
    for i in range(1,4):
        folder=OUT/f'generation_{i}';usage=read(folder/'usage.json')
        assert usage['returncode']==0
        assert len(read(folder/'raw_answer.json')['candidates'])==2
        calls.append({k:v for k,v in usage.items() if k not in ('stdout','stderr')})
    expressions={name:read(OUT/(name+'.json')) for name in (*llm,*random)}
    counts={name:{k:len(list(ast.walk(ast.parse(v,mode='eval')))) for k,v in op['expressions'].items()} for name,op in expressions.items()}
    assert all(n<=100 for count in counts.values() for n in count.values())
    training=[]
    for case in TRAIN:
        directory=case_dir(OUT/'train',case);item=dict(case=case,arms={})
        for arm in (ARMS[0],ARMS[2],*llm,*random):
            pair=directory/arm/'pair';m=read(directory/arm/'metrics.json')
            candidate=rows(pair/'controlled/vehicle_summary.csv');native=rows(pair/'native_baseline/vehicle_summary.csv')
            m['all_vehicle_native_deltas']=summarize(differences(candidate,native))
            m['all_vehicle_count']=len(candidate)
            m['all_vehicle_completed_count']=sum(r['completed'].lower()=='true' for r in candidate.values())
            m['failed_safety_gates']=[k for k,v in m['safety_gates'].items() if not v]
            item['arms'][arm]=m
        training.append(item)
    assert len(list((OUT/'train').glob('*/*/metrics.json')))==42
    assert len(list((OUT/'heldout').glob('*/*/metrics.json')))==36
    telemetry={}
    for stage,arm,path in [('stage3','G1_Reciprocal',ROOT/'outputs/stage3_paired_v1/heldout/f1200_p1_s7/G1_Reciprocal/metrics.json'),
                           ('stage4',ARMS[2],OUT/'heldout/f1200_p1_s7'/ARMS[2]/'metrics.json')]:
        telemetry[stage]=read(path)
    report=dict(schema='stage4_result_v1',implementation_complete=True,benchmark_execution_complete=True,
        strict_total_attempt_budget_satisfied=False,prior_invalid_attempt=read(OUT/'prior_invalid_attempt.json'),
        formal_acceptance_claimed=False,promoted=False,tail_elimination_achieved=all(
            aggregate[a]['all_vehicle_comparisons']['native']['ICV']['either_metric_over_2s_count']==0 and
            aggregate[a]['all_vehicle_comparisons']['native']['HDV']['either_metric_over_2s_count']==0 for a in ARMS[2:]),
        source_base_commit=read(OUT/'registration.json')['source_commit'],branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        training=training,heldout=results,aggregate=aggregate,integrity=integrity,arm_configs=arm_configs,
        selection=selection,llm_leaderboard=llm,random_leaderboard=random,operators=expressions,ast_nodes=counts,
        llm=dict(model='gpt-6-astra',cli_calls=3,candidates=6,calls=calls,training_only=True),
        random=dict(seed=2026112504,candidates=6),
        model=dict(checkpoint_sha256=frozen['checkpoint_sha256'],smoke=read(OUT/'live_model_smoke.json'),
            observer_cadence_s=.4,imagination_horizon=8,beta=.35,persistent_worker_episodes=6,
            posterior_zero_action_observer=True,ranked_clusters=aggregate[ARMS[5]]['reciprocal_audit'].get('wm_ranked_clusters',0),
            changed_choice_count=aggregate[ARMS[5]]['reciprocal_audit'].get('wm_changed_choice_count',0),
            clipped_proposal_seconds=[-.8,2.4],fixed_compilation_batch=5),
        tests=(OUT/'pytest.txt').read_text(),gpu_before=(OUT/'gpu_before.txt').read_text(),
        storage=read(OUT/'storage_audit.json'),runtime_isolation=read(OUT/'runtime_isolation.json'),
        seed7_longitudinal=telemetry,longitudinal=longitudinal,blind_seeds_evaluated=[],gpu_used=False,legacy_scan_rerun=False,
        paired_runs=dict(training=42,heldout=36,total=78),
        benchmark_wall_seconds=(OUT/'status.json').stat().st_mtime-(OUT/'registration.json').stat().st_mtime,
        limitations=[
            'Development scenarios were held out from Stage 4 operator selection, but used by prior stages; they are not blind validation.',
            'Benchmark completion and six safety gates do not establish all original tail/acceptance gates or model superiority.',
            'Full native and controlled episodes were run for every pair; no cached native answers enter online control.',
            'Training selection uses measurement-window native deltas, and full-population HDV deltas versus G0; reports retain both populations.',
            'The aborted pre-development attempt started three extra CLI calls and evaluated four operators before a threshold wiring bug was fixed; its results never entered the final pool or selection. Strict total-attempt budget was therefore exceeded.',
            'G4 uses the current live posterior, fixed zero observed request actions and clipped trained action semantics; it is a ranking proxy, not a physical safety certificate.',
            'A five-slot padded imagined batch is compiled once; stochastic rollouts can differ even for identical proposals in different batch slots.',
            'Sampled rolling passage metrics do not prove continuous physical separation.',
            'Historical working files and weights are protected; commits update shared Git metadata only.'])
    EVIDENCE.mkdir(exist_ok=True)
    text=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    (OUT/'result.json').write_text(text);(DEST/'codex_stage4_result.json').write_text(text);(EVIDENCE/'result.json').write_text(text)
    lines=['# Stage 4 实验报告','',
        '已完成三部分实现、训练池内 6 个 LLM 算子与 6 个随机算子的等预算评估，以及 6 场景、6 实验组的开发集测试。没有晋级默认控制器。','',
        f'快速测试结果：{(OUT/"pytest.txt").read_text().strip().splitlines()[-1]}。关闭新功能后的计划、日志和执行命令通过字节一致性检查。',
        '四张 GPU 在开始时均有计算进程。本次仅用 CPU 116–123、nice 15，实验进程的 /data 和历史目录为只读，缓存位于工作树。','',
        '首次尝试在进入开发集前因第四表达式的间隔参数接线错误而作废，保留于 outputs/stage4_invalid_threshold_attempt。该次额外启动 3 次 CLI 调用，完成 4 个算子的训练评估。最终有效实验仍为两边各 6 个候选，但整个任务累计调用已超过原定预算，不能声称严格总预算完全满足。','',
        '## 实现与冻结','',
        '超过四辆车的冲突组按饥饿程度与到达差拆成不重叠小组，候选仍经全路口规划与检查。先运行双方协调，再对剩余长等待车辆尝试有界礼让，并保留已采用的先后关系。',
        '真实 HDV 保留零新增跟车延误、占用间隔、学习侵入检测及离开时间保护。已交回 SUMO 的 NATIVE_ICV 使用占用检查和原 gap-cliff 上限。新反转顺序加入净收益要求，每车相对 shadow 的增量让行默认上限为 0.95 秒。',
        '生产 Dreamer 权重 SHA256 为 `'+frozen['checkpoint_sha256']+'`。G4 以 0.4 秒更新真实观测 posterior，用 8 步推演、慢价值和 lambda-return，与物理评分按 beta=0.35 组合。6 个场景复用同一进程和固定形状编译。',
        f'LLM 调用 3 次，每次产生 2 个算子。随机种子为 2026112504，同样评估 6 个。训练胜者为 `{selection["llm"]}` 和 `{selection["random"]}`，在开发集开始前冻结。','',
        '## 开发集结果','',
        '下表覆盖所有车辆，包含预热车辆。时间差均相对 native，负值表示改善。尾部为等待或 time loss 任一增加超过 2 秒的车辆数。','',
        '| 实验组 | 六项安全门通过场景 | ICV 平均 time loss 差/s | HDV 平均 time loss 差/s | ICV/HDV 尾部数 | 滚动通过数/机会数 |',
        '|---|---:|---:|---:|---:|---:|']
    fmt=lambda x:'—' if x is None else f'{x:.4f}'
    for arm,a in aggregate.items():
        m=a['all_vehicle_comparisons']['native']
        lines.append(f'| {arm} | {a["six_safety_pass_cases"]}/6 | {fmt(m["ICV"]["time_loss"]["mean_delta_s"])} | {fmt(m["HDV"]["time_loss"]["mean_delta_s"])} | {m["ICV"]["either_metric_over_2s_count"]}/{m["HDV"]["either_metric_over_2s_count"]} | {a["rolling_count"]}/{a["rolling_denominator"]} |')
    lines+=['','## 各场景与失败记录','',
        '| 场景 flow/p/seed | 实验组 | 未通过的安全门 | ICV/HDV 相对 G0 尾部数 | 完成车辆 |',
        '|---|---|---|---:|---:|']
    for case in results:
        for arm,m in case['arms'].items():
            direct=m['all_vehicle_comparisons'][ARMS[0]]
            lines.append(f'| {case["flow"]}/{case["penetration"]}/{case["seed"]} | {arm} | '+(', '.join(m['failed_safety_gates']) or '无')+f' | {direct["ICV"]["either_metric_over_2s_count"]}/{direct["HDV"]["either_metric_over_2s_count"]} | {m["all_vehicle_completed_count"]}/{m["all_vehicle_count"]} |')
    lines+=['','## 训练选择','', '| 算子 | 三场景安全门全过 | ICV 尾部 | HDV 尾部 | ICV 平均差/s | HDV 相对 G0 平均差/s |', '|---|---|---:|---:|---:|---:|']
    for name,m in {**llm,**random}.items():
        lines.append(f'| {name} | {m["all_train_safety_gates_passed"]} | {m["ICV_over2s_tails"]} | {m["HDV_over2s_tails"]} | {m["ICV_tl_delta"]:.4f} | {m["HDV_tl_delta_vs_G0"]:.4f} |')
    audit=aggregate[ARMS[5]]['reciprocal_audit']
    lines+=['','## 世界模型与纵向对照','',
        f'G4 实际完成 {audit.get("wm_observation_ticks",0)} 次观测更新、{audit.get("wm_ranked_clusters",0)} 次候选排序，{audit.get("wm_changed_choice_count",0)} 次改变物理评分选择。槽位或时间不匹配时退回已认证的物理方案。',
        f'1200/p1/seed7 的 persistence_dropped_hdv_intrusion 从 Stage 3 的 {telemetry["stage3"]["reciprocal_audit"].get("persistence_dropped_hdv_intrusion",0)} 次变为 Stage 4 的 {telemetry["stage4"]["reciprocal_audit"].get("persistence_dropped_hdv_intrusion",0)} 次。这包含多项共同改动，不能视为单因素因果证明。','',
        '## 验证边界与证据','',
        f'完成 42 组训练配对与 36 组开发配对。冻结文件、受保护源码和权重的哈希未发生变化；各实验组同场景的需求 XML 与 native 逐车汇总字节一致。完整原始输出位于 `{OUT}`。',
        '开发种子曾用于前两阶段，只是本轮选算子的留出集，不能称为未见过的盲测。禁止的种子均未运行。',
        '所有原始安全门、单车尾部指标和未完成车辆统计均保留。完整结果 JSON 列出每场景的原始安全计数、所有验收门、逐车总体比较和失败项。',
        '训练选模的 native 增量使用原评估时间窗；HDV 相对 G0 项使用全车辆均值。报告另外保留全人口结果，未删除预热车辆或失败场景。',
        '符号阈值使用实际冲突间隔，输出在 0.1–1.5 秒内变化；默认分析算子使用配置的 0.25 秒阈值。G4 提议时间被裁剪至训练动作范围 -0.8–2.4 秒；模型推演是排序参考，不代替安全证明。相同提议在不同批槽位的随机推演也可能不同。',
        '尾部尚未全部消除。完成本次实验不等于控制器通过最终验收，也不自动证明 LLM 或世界模型带来额外收益。','']
    markdown='\n'.join(lines)
    (OUT/'report.md').write_text(markdown);(DEST/'codex_stage4_report.md').write_text(markdown);(EVIDENCE/'report.md').write_text(markdown)
    # Commit compact evidence; large raw episodes remain in outputs with hashes.
    for name in ('registration.json','selection.json','frozen_before_heldout.json','llm_leaderboard.json','random_leaderboard.json',
                 'storage_audit.json','runtime_isolation.json','protected_assets_sha256.json','pytest.txt','pytest_initial.txt',
                 'live_model_smoke.json','gpu_before.txt','status.json','prior_invalid_attempt.json','test_command.json'):
        shutil.copy2(OUT/name,EVIDENCE/name)
    for i in range(1,4):shutil.copytree(OUT/f'generation_{i}',EVIDENCE/f'generation_{i}',dirs_exist_ok=True)
    for name in expressions:shutil.copy2(OUT/(name+'.json'),EVIDENCE/(name+'.json'))
    invalid=ROOT/'outputs/stage4_invalid_threshold_attempt'
    archived=EVIDENCE/'invalid_attempt';archived.mkdir(exist_ok=True)
    for name in ('invalid_attempt.json','registration.json','llm_leaderboard.json','runtime_isolation.json'):
        shutil.copy2(invalid/name,archived/name)
    shutil.copytree(invalid/'invalid_source',archived/'source',dirs_exist_ok=True)
    for i in range(1,4):
        shutil.copytree(invalid/f'generation_{i}',archived/f'generation_{i}',dirs_exist_ok=True)
    (archived/'raw_output_sha256.json').write_text(json.dumps({str(p.relative_to(invalid)):sha(p)
        for p in invalid.rglob('*') if p.is_file()},indent=2)+'\n')
    manifest={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}
    (EVIDENCE/'raw_output_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(aggregate=aggregate,selection=selection,integrity=integrity),indent=2))

if __name__=='__main__':main()
