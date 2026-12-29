"""Materialize honest interim status. This is never an acceptance override."""
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage7_tail_diagnosis import sha,write

def main():
    e=ROOT/'stage7_evidence';before=json.loads((e/'before.json').read_text())
    trials=[]
    for root in sorted((ROOT/'outputs').glob('stage7_*')):
        if not (root/'frozen_trial_inputs.json').exists(): continue
        cases=[]
        for p in sorted(root.glob('*/*/metrics.json')):
            m=json.loads(p.read_text());cases.append(dict(case=p.parent.parent.name,metrics=m))
        workers=json.loads((root/'workers.json').read_text()) if (root/'workers.json').exists() else []
        trials.append(dict(name=root.name,complete=(root/'summary.json').exists(),cases=cases,
            workers=workers,failed_workers=[w for w in workers if w['returncode']],
            six_safety_pass_cases=sum(all(c['metrics']['safety_gates'].values()) for c in cases),
            no_regression_pass_cases=sum(c['metrics']['no_regression_passed'] for c in cases),
            stage_acceptance_pass_cases=sum(c['metrics']['stage_acceptance'] for c in cases),
            frozen_trial_inputs=json.loads((root/'frozen_trial_inputs.json').read_text())))
    integrity={kind:dict(count=len(before[kind]),changes=[p for p,h in before[kind].items() if sha(ROOT/p)!=h])
               for kind in ('assets','gates','evidence')}
    evolution=ROOT/'outputs/stage7_evolution_v1';gpu=ROOT/'outputs/stage7_gpu_dreamer'
    calls=[dict(path=str(p.parent.relative_to(ROOT)),**json.loads(p.read_text())) for p in evolution.glob('generation_*/started.json')]
    updates=sum(sum(1 for line in p.open() if line.strip()) for p in gpu.glob('step_*/updates.jsonl'))
    tests_log=e/'full_pytest_isolated_v4_retry2.log'
    result=dict(stage=7,complete=False,status='training_iteration',updated_at=time.time(),
        stage_acceptance=False,no_regression_passed=False,formal_acceptance_passed=None,
        formal_acceptance_status='not_run; development prerequisites not met',
        official_validation_attempts=0,blind_holdout_seeds_used=False,dev_evaluations_run=0,
        llm_cli_calls=len(calls),llm_calls=calls,gpu_updates=updates,promoted_to_default=False,integrity=integrity,trials=trials,
        tests=dict(initial_full_collection=2834,full_suite_passed=None,
            full_execution_log=str(tests_log.relative_to(ROOT)),
            log_tail=tests_log.read_text()[-5000:] if tests_log.exists() else None,
            note='Full suite runs in a writable copy with original paths read-only. Unregistered real SUMO seeds are rejected.'))
    write(e/'result.json',result)
    lines=['# Stage 7 训练进展（未完成）','',
        f'目前仍未达到验收。DEV 和正式验证尚未启动，正式验证种子保持封存。已发起 {len(calls)} 次 LLM 调用，Stage 7 CUDA 更新已记录 {updates} 步。','',
        '| 训练实验 | 已完成场景 | 六项安全通过 | 14 项监督通过 | 阶段验收通过 |',
        '|---|---:|---:|---:|---:|']
    for t in trials:
        n=len(t['cases']);lines.append(f"| {t['name']} | {n} | {t['six_safety_pass_cases']}/{n} | {t['no_regression_pass_cases']}/{n} | {t['stage_acceptance_pass_cases']}/{n} |")
    lines+=['','计分门槛由原始评估器计算。逐车原始结果和失败日志完整保留在各实验目录。`formal_acceptance_passed` 为 null，表示正式矩阵尚未执行，不能当作通过。',
        '', '已核对 551 项受保护资产、5 个验收文件、348 个前六阶段证据文件，变化列表见 result.json。',
        '', '初步发现：直接解除限速会增加尾部并造成安全退化；超预算后回交恢复了当前训练集的安全，但仍有等待收益不足和密集流量尾部。上游等待保护已消除部分尾车，尚无整体验收成功证据。',
        '', '完整 pytest 收集到 2834 项。此前运行的针对性回归不能冒充全量测试通过。旧集成测试会启动包括 seed 42 的历史矩阵，执行时必须防止消耗本次正式验证或使用未注册训练种子。','']
    (e/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(trials=len(trials),pairs=sum(len(t['cases']) for t in trials),integrity=integrity)))

if __name__=='__main__':main()
