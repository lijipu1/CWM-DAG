"""Publish a factual Stage 11 report after M2 data and M3 figure verification."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import EVIDENCE,write,sha
from scripts.stage11_m2_metrics import SOTA,ABLATIONS


def main():
    from scripts.stage11_resources import protect_worker,wait_for_memory
    protect_worker();wait_for_memory()
    master=json.loads((EVIDENCE/'trc_stage11_master_results.json').read_text())
    audit=json.loads((EVIDENCE/'stage11_m2_integrity.json').read_text())
    figures=json.loads((EVIDENCE/'figures_v7/verification.json').read_text())
    assert master['complete'] and audit['passed'] and figures['passed'] and figures['synced']
    review=json.loads((EVIDENCE/'figures_v7/manual_review.json').read_text())
    assert review['reviewed_figures']==13 and review['all_reviewed']
    assert set(review['figures'])==set(figures['outputs'])
    for name,record in review['figures'].items():
        assert record['pdf_sha256']==figures['outputs'][name]['pdf_sha256']
        assert record['render_sha256']==sha(EVIDENCE/'figures_v7/pdf_render'/(name+'.png'))
    assert len(master['benchmark_cases'])==54 and master['strict_joint_50_summary']['scenario_count']==50
    from scripts.stage11_m2_temporal_audit import verify
    temporal=verify()
    lines=['# Stage 11 M2 / M3 最终执行报告','',
        'M2 数据与来源审计通过，M3 的 13 张图已验证并同步。实验完成不等于所有科学指标达到目标。',
        '', '## 域定义与数据范围','',
        '主分析采用用户在 M1 完成后明确授权的全车停止等待时间优势域，共 27 个单元、54 个场景，覆盖 800–2800 veh/h。严格三指标联合优势域保留为 25 个单元、50 个场景，覆盖 800–2400 veh/h。严格域使用同一套六流量训练模型，只限制评估场景，不是另一套训练实验。两个域均来自同一组 M1 评估结果，统计检验属于条件性描述分析，并非独立确认性检验。',
        '', '| Q (veh/h) | 等待优势 p* | 严格联合 p* | 主域场景数 | 严格域场景数 |', '|---:|---:|---:|---:|---:|']
    m1=json.loads((EVIDENCE/'m1_summary.json').read_text())
    for q,row in m1['crossovers']['by_flow'].items():
        n=sum(c[0]==int(q) for c in master['benchmark_cases'])
        strict_n=sum(c[0]==int(q) for c in master['strict_joint_50_summary']['benchmark_cases'])
        lines.append(f"| {q} | {row['p_star_by_metric']['All_waiting_time']} | {row['p_star_joint'] if row['p_star_joint'] is not None else '未建立'} | {n} | {strict_n} |")
    lines.extend(['',f"M1 已测网格的 Q_crit 为 {m1['crossovers']['Q_crit_grid']} veh/h，这是已测连续低需求优势区间的上端，不是已识别的连续物理阈值。未对未测流量或渗透率插值。"])

    lines.extend(['', '11 个 SOTA 方法对应 594 个方法场景记录，8 个消融行对应 432 个引用。A0 与 CGC-Statutory、A6 与 Ours 共享记录，合并后为 918 个唯一方法场景，其中 702 个新增运行、216 个复用 M1。',
        '','## 主域 SOTA 汇总','',
        '各延误指标按完整生成车辆群体加权；未完成车辆保留在分母，其观测延误为截尾下界。Rolling 分母使用同场景冻结的共同几何冲突机会集合；路径改变或未完整观测的通行不算成功，但保留在分母中。','',
        '| 方法 | ICV 等待 s | ICV 损失 s | 全车等待 s | 全车损失 s | 完成率 % | Rolling % | ICV/总碰撞 | 严重冲突 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for m in SOTA:
        t=master['tables'][m]['Overall'];r=t['rolling_pct']
        lines.append(f"| {m} | {t['ICV']['waiting_time']:.3f} | {t['ICV']['time_loss']:.3f} | {t['All']['waiting_time']:.3f} | {t['All']['time_loss']:.3f} | {t['completion_pct']:.3f} | {r:.3f} | {t['icv_collisions']}/{t['collisions']} | {t['critical_conflicts']} |")
    lines.extend(['','## 严格联合域敏感性分析','',
        '| 方法 | ICV 等待 s | ICV 损失 s | 全车等待 s | 全车损失 s | 完成率 % |', '|---|---:|---:|---:|---:|---:|'])
    for m in SOTA:
        t=master['strict_joint_50_summary']['tables'][m]['Overall']
        lines.append(f"| {m} | {t['ICV']['waiting_time']:.3f} | {t['ICV']['time_loss']:.3f} | {t['All']['waiting_time']:.3f} | {t['All']['time_loss']:.3f} | {t['completion_pct']:.3f} |")
    lines.extend(['','## 八行消融','', '| 变体 | ICV 等待 s | ICV 损失 s | 完成率 % | Rolling % | ICV/总碰撞 |', '|---|---:|---:|---:|---:|---:|'])
    for m in ABLATIONS:
        t=master['tables'][m]['Overall']
        lines.append(f"| {m} | {t['ICV']['waiting_time']:.3f} | {t['ICV']['time_loss']:.3f} | {t['completion_pct']:.3f} | {t['rolling_pct']:.3f} | {t['icv_collisions']}/{t['collisions']} |")
    ablation={m:master['tables'][m]['Overall'] for m in ABLATIONS}
    lines.extend(['',
        f"消融中，A3 默认算子的 ICV 平均时间损失为 {ablation['A3_CPDAG_NRCE_DefaultOp']['ICV']['time_loss']:.3f} s，完整 A6 为 {ablation['A6_Full_Ours']['ICV']['time_loss']:.3f} s；两者 ICV 碰撞分别为 {ablation['A3_CPDAG_NRCE_DefaultOp']['icv_collisions']} 和 {ablation['A6_Full_Ours']['icv_collisions']}。A5（LLM 六候选）为 {ablation['A5_CPDAG_NRCE_LLM6']['ICV']['time_loss']:.3f} s，A4（随机六候选）为 {ablation['A4_CPDAG_NRCE_Random6']['ICV']['time_loss']:.3f} s。这组描述性结果不支持宣称 LLM 六候选或完整模块组合带来了稳定的额外效率收益，也不能据此断言差异具有统计显著性。"])
    lines.extend(['','## 六档流量延迟 P99（ms）','', '| 方法 | 800 | 1200 | 1600 | 2000 | 2400 | 2800 |', '|---|---:|---:|---:|---:|---:|---:|'])
    for m in SOTA:
        if m in ('NonCoop-Rule','Signal-Control'):continue
        values=[master['latency']['results'][m][str(q)]['p99_ms'] for q in (800,1200,1600,2000,2400,2800)]
        lines.append('| '+m+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
    ours_timing=master['latency']['results']['Ours']
    timing_failures=[q for q in (800,1200,1600,2000,2400,2800) if ours_timing[str(q)]['p99_ms']>200]
    lines.extend(['', 'Ours 的 P99 超过 200 ms 的流量档为 '+(', '.join(map(str,timing_failures))+' veh/h。' if timing_failures else '无。')+
        '这不代表所有步骤均满足预算。各档预热后超限比例为 '+
        '、'.join(f"{q}: {ours_timing[str(q)]['exceed_200ms_pct']:.3f}%" for q in (800,1200,1600,2000,2400,2800))+
        '。JSON 中 max_all_ticks_ms 包含预热期，不能当作预热后最大值。',''])
    lines.extend(['','单进程隔离完整回合测量，t ≥ 60 s；包括观测、路侧决策、车辆决策和执行，不包括 SUMO 步进与输出写盘。200 ms 预算的超限比例和最大延迟保留在主 JSON。延迟测试使用种子 42；800–2400 veh/h 的 p=0.8，2800 veh/h 的 p=1.0，以保持在主域内。最后一档同时改变流量与渗透率，不能解释为纯流量的因果效应。','',
        '## 训练、校准与科学限制','',
        'PPO、MAPPO、SAC 各完成 24 回合，使用 2101–2124，与正式评估种子 42/73、校准种子 3101–3112 分离。检查点包含持续训练的参数、优化器、随机状态和 SAC 回放。24 回合是预先固定的训练预算，不是收敛证明；跨流量回报曲线同时受任务难度变化影响。',
        '', '| 算法 | 回合 | 完成车辆/生成车辆 | ICV/总碰撞 |', '|---|---:|---:|---:|'])
    out=ROOT/'outputs/stage11_trc_peak/m2_training'
    for m in ('PPO','MAPPO','SAC'):
        rs=[json.loads(p.read_text()) for p in out.glob('*/'+m+'/complete.json')]
        lines.append(f"| {m} | {len(rs)} | {sum(r['completed'] for r in rs)}/{sum(r['generated_population'] for r in rs)} | {sum(r['icv_collisions'] for r in rs)}/{sum(r['total_collisions'] for r in rs)} |")
    lines.extend(['',
        '正式 Ours 54 场景 ICV 碰撞为零，但独立校准 (2400, 0.8, 3110) 有 1 次 ICV 碰撞。该单元在新的主域内，在严格联合域外。独立校准 (2000, 0.6, 3107) 仅完成 272/341。不能宣称域内所有新种子都安全或全部完成。',
        '', '占用下界经验覆盖率 97.340%，低于名义 99.5%；native NCF 为 94.478%，低于 95%。受控轨迹 NCF 转移检查为 81.080%，其中 native-entry 之前子集为 94.769%。转移检查不是新的保形保证；重复预测存在相关性，支持域外、截尾和舍入限制均保留在校准报告。',
        '', 'M1 的 36 场景回归平均 ICV 时间损失为 1.646 s，未满足原 1.56 s 门槛。M1 历史资源审计保留一次 CPU 并发超限及监控间隙；未通过状态未被改写。3000 veh/h 单种子检查未证实出口合流饱和。',
        '', f"M1 中有 {len(json.loads((EVIDENCE/'legacy_preclaim_runs.json').read_text())['runs'])} 个早期基线运行缺少后来引入的启动/复制来源记录。这些完成结果按用户要求保留，并作事后哈希锁定；没有补造缺失的事前记录。新增的 702 次 M2 正式实验另有完整的事前冻结和启动顺序审计。",
        '', '主 JSON 同时包含主域与严格域的配对双侧 Wilcoxon / Holm 检验、完整配对敏感性分析、全车等待与损失检验、HDV 外部性、TTC/PET/DRAC、尾部 P50/P90/P95/P99。',
        '', '## 工程和图形验收','',
        f"M2 审计覆盖 {audit['audited_runs']}/{audit['expected_runs']} 个正式方法场景，另有 {audit['audited_auxiliary_runs']} 个训练、校准和延迟回合。最小可用内存 {audit['minimum_available_kb']/1048576:.2f} GiB；最多 {audit['maximum_processes']} 个被监控进程。GPU 0 未用于本任务，计算使用 GPU 1/2/3，显存比例 0.22，子进程 OOM 分数 800。",
        '', '13 张原生矢量 PDF 与 300-DPI PNG 已重新计算数值和几何审计，按 300-DPI 测量的文字重叠、画布溢出及文字与标记/引线/坐标轴/刻度间距小于 6 px 的问题均为零；文本为纯黑 Times New Roman，数学符号使用同字体。图 8 包含真实轨迹鸟瞰图和同步三行遥测。',
        '', '最终文件同步到 paper_trc/figures/ 与指定 Antigravity 目录。13 张最终 PDF 的逐张视觉复查记录与 PDF/渲染图哈希绑定。所有源输入、输出和冻结文件哈希均有记录。独立时间顺序审计核实 702 次新增正式实验都在输入冻结之后启动，载入的运行器和控制器源码哈希一致。',
        '', '## 产物','', '- trc_stage11_master_results.json', '- stage11_m2_integrity.json', '- m2_plan.json', '- conformal_highflow_audit.json', '- figures_v7/manifest.json', '- figures_v7/verification.json',''])
    lines.extend(['','## 六档流量分表',''])
    test_report=json.loads((EVIDENCE/'figure_audit_tests_final.json').read_text())
    assert test_report['passed'] and test_report['test_count']==12
    assert all(sha(ROOT/name)==digest for name,digest in test_report['source_sha256'].items())
    footprint={p.name:sum(f.stat().st_blocks*512 for f in p.rglob('*') if f.is_file())
               for p in (ROOT/'outputs/stage11_trc_peak').glob('m2_*') if p.is_dir()}
    allocated_gib=sum(footprint.values())/1024**3
    lines[-2:-2]=['',f"图形回归测试 {test_report['test_count']}/12 通过，独立数值复核 {figures['numeric_checks']} 项通过。M2 四组输出合计占用 {allocated_gib:.2f} GiB，超过此前建议的 10 GB 目标；为保持审计来源完整，已核验文件继续保留。所有回合结束后 /tmp/stage11_work 为空。"]
    assert not list(Path('/tmp/stage11_work').iterdir())
    for q in (800,1200,1600,2000,2400,2800):
        lines.extend([f'### {q} veh/h','',
            '| 方法 | ICV等待 s | ICV损失 s | 全车等待 s | 全车损失 s | 完成率 % | Rolling % | ICV/总碰撞 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for m in SOTA:
            t=master['tables'][m][str(q)]
            lines.append(f"| {m} | {t['ICV']['waiting_time']:.3f} | {t['ICV']['time_loss']:.3f} | {t['All']['waiting_time']:.3f} | {t['All']['time_loss']:.3f} | {t['completion_pct']:.3f} | {t['rolling_pct']:.3f} | {t['icv_collisions']}/{t['collisions']} |")
        lines.append('')
    lines.extend(['## SSM、外部性与单车尾部','',
        '| 方法 | TTC/PET/DRAC | 急刹事件 | HDV损失增量 s | ICV损失 P50/P90/P95/P99 s |',
        '|---|---:|---:|---:|---|'])
    for m in SOTA:
        t=master['tables'][m]['Overall'];v=t['ICV']['time_loss_observed_quantiles']
        tail='/'.join(f'{v[str(q)]:.3f}' for q in (50,90,95,99))
        lines.append(f"| {m} | {t['critical_ttc']}/{t['critical_pet']}/{t['critical_drac']} | {t['emergency_braking']} | {t['HDV']['time_loss_delta']:+.3f} | {tail} |")
    lines.extend(['','## 配对统计（Holm校正）','',
        '每个结局在十个 SOTA 对照间校正。表内增量为 Ours 减对照的场景均值，负值表示观测成本较低；截尾配对数量单列。完整配对敏感性分析和未经校正的 p 值均保留在主 JSON。','',
        '| 域 | 对照 | 结局 | 配对 n | 均值增量 s | Holm p | 截尾配对 |',
        '|---|---|---|---:|---:|---:|---:|'])
    for name,tests in [('主域54',master['wilcoxon']),('严格域50',master['strict_joint_50_summary']['wilcoxon'])]:
        for m in SOTA[:-1]:
            for outcome,v in tests[m].items():
                lines.append(f"| {name} | {m} | {outcome} | {v['n']} | {v['mean_paired_delta']:+.4f} | {v['holm_p']:.6g} | {v['censored_pair_count']} |")
    lines.append('')
    (EVIDENCE/'trc_stage11_final_report.md').write_text('\n'.join(lines))
    write(EVIDENCE/'all_milestones_status.json',dict(stage='authorized_M2_M3_artifacts_verified',running=False,complete=True,time=time.time(),
        primary_scenarios=54,strict_scenarios=50,formal_runs=audit['audited_runs'],figures=13,
        scientific_target_failures_preserved=True,m1_resource_compliance_passed=False,
        report_sha256=sha(EVIDENCE/'trc_stage11_final_report.md')))
    print('\n'.join(lines))


if __name__=='__main__':main()
