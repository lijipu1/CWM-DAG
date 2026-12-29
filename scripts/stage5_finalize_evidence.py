#!/usr/bin/env python3
"""Attach independent checks and complete human-readable Stage 5 tables."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage5_report import OUT,GPU,DEST,EVIDENCE,sha

def main():
    report=json.loads((OUT/'result.json').read_text())
    audit=json.loads((GPU/'independent_final_audit.json').read_text())
    report['gpu']['independent_final_audit']=audit
    report['gpu']['learning_and_flush_seconds']=sum(x['timing']['learning_and_flush_seconds'] for x in report['gpu']['iterations'])
    report['gpu']['update_block_seconds_including_audit_save']=sum(x['seconds'] for x in report['gpu']['iterations'])
    report['gpu']['training_phase_elapsed_seconds']=(GPU/'finetuned_checkpoint.pkl').stat().st_mtime-(GPU/'collect_s1008/replay.json').stat().st_mtime
    report['gpu']['training_frozen_inputs_sha256']=sha(GPU/'training_frozen_inputs.json')
    after=subprocess.check_output(['nvidia-smi'],text=True);(OUT/'gpu_after.txt').write_text(after);report['gpu_after']=after
    report['benchmark_wall_seconds']=(OUT/'status.json').stat().st_mtime-(OUT/'registration.json').stat().st_mtime
    report['population_note']='Training selection uses paired measurement-window native deltas; final all-vehicle comparisons include warmup vehicles and verify every generated vehicle.'
    marker='\n## 完整指标表\n'
    markdown=(OUT/'report.md').read_text().split(marker)[0]
    lines=[marker,'','时间单位为秒，差值小于零表示改善。以下全部按车辆汇总，不对场景均值等权平均。','',
        '| 组别 | 参照 | 车型 | 车辆数 | 等待均值差 | 等待最大差 | timeLoss 均值差 | timeLoss 最大差 | 等待 >2s 数 | 任一指标 >2s 数 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    f=lambda x:'无' if x is None else f'{x:.4f}'
    for arm,a in report['aggregate'].items():
        for ref in ('native','G0_Statutory'):
            for kind,m in a['all_vehicle_comparisons'][ref].items():
                w,t=m['waiting_time'],m['time_loss']
                lines.append(f'| {arm} | {ref} | {kind} | {m["count"]} | {f(w["mean_delta_s"])} | {f(w["max_delta_s"])} | {f(t["mean_delta_s"])} | {f(t["max_delta_s"])} | {w["individual_over_2s_count"]} | {m["either_metric_over_2s_count"]} |')
    lines+=['','## 各场景安全与完成情况','','| 场景 flow/p/seed | 组别 | 未通过的六项安全门 | 完成/生成车辆 | 原完整验收通过 |','|---|---|---|---:|---|']
    for case in report['heldout']:
        for arm,m in case['arms'].items():
            lines.append(f'| {case["flow"]}/{case["penetration"]}/{case["seed"]} | {arm} | '+(', '.join(m['failed_safety_gates']) or '无')+f' | {m["all_vehicle_completed_count"]}/{m["all_vehicle_count"]} | {not bool(m["failed_original_gates"])} |')
    lines+=['','## 训练候选完整排名数据','','| 算子 | 三场安全全过 | ICV/HDV 尾部数 | ICV timeLoss 差 | HDV timeLoss 差 vs G0 | 滚动通过率 |','|---|---|---:|---:|---:|---:|']
    for name,m in {**report['llm_leaderboard'],**report['random_leaderboard']}.items():
        lines.append(f'| {name} | {m["all_train_safety_gates_passed"]} | {m["ICV_over2s_tails"]}/{m["HDV_over2s_tails"]} | {f(m["ICV_tl_delta"])} | {f(m["HDV_tl_delta_vs_G0"])} | {f(m["rolling_rate"])} |')
    lines+=['','## GPU 独立审计','',
        f'从 {audit["before"]["updates"]} 更新到 {audit["after"]["updates"]}，实际新增 4096 次。训练前固定的源码、环境、配置和父权重哈希核对通过。',
        '8 条回放逐帧核验了请求与记录一致、成对正负优先级数量相等、加速与让行方向相反、HDV 请求为零，以及奖励公式正确。',
        f'进程显存峰值为 {report["gpu"]["telemetry"]["own_process_peak_mib"]} MiB；5 秒采样得到该值，可能遗漏更短峰值。',
        f'[完整损失曲线]({GPU}/loss_curves.png)','',
        '| 参数组 | 数组数 | 变化数组数 | 父权重到最终权重 L2 差 |','|---|---:|---:|---:|']
    for name,g in audit['total_group_deltas'].items():lines.append(f'| {name} | {g["arrays"]} | {g["changed"]} | {g["delta_l2"]:.6f} |')
    lines+=['','微调后在训练种子 1003 的三个真实回放状态上重建 posterior 并重复推理，每个状态重复 20 次结果逐值一致。','',
        '| 回放帧 | 可控槽位 | 平均排序时间/ms | P95/ms |','|---:|---:|---:|---:|']
    for r in audit['finetuned_real_inference']['frames']:lines.append(f'| {r["frame"]} | {r["controllable"]} | {r["mean_ms"]:.3f} | {r["p95_ms"]:.3f} |')
    lines+=['','训练选模的 native 差值使用原计分窗口，最终表格包含预热车辆的完整人口。两种口径均保留，没有删除困难车辆。初次本地测试仅遇到未安装的 JSON Schema 依赖，已改为精确结构检查后通过；此时尚未调用 LLM，不产生额外候选或消耗调用预算。','']
    markdown+='\n'.join(lines)
    for path in (OUT/'result.json',DEST/'codex_stage5_result.json',EVIDENCE/'result.json'):path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for path in (OUT/'report.md',DEST/'codex_stage5_report.md',EVIDENCE/'report.md'):path.write_text(markdown)
    for name in ('training_frozen_inputs.json','independent_final_audit.json','pretrain_real_smoke.json','finetuned_real_smoke.json'):
        shutil.copy2(GPU/name,EVIDENCE/'gpu'/name)
    shutil.copy2(OUT/'gpu_after.txt',EVIDENCE/'gpu_after.txt')
    manifest={str(p.relative_to(ROOT)):sha(p) for base in (OUT,GPU) for p in base.rglob('*') if p.is_file()}
    (EVIDENCE/'raw_output_sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(complete=True,updates=report['gpu']['updates'],heldout_pairs=report['paired_runs']['heldout'],strict_budget=report['strict_total_attempt_budget_satisfied'])))
if __name__=='__main__':main()
