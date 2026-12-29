"""Write a factual execution report; missing evidence never implies acceptance."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_benchmark import EVIDENCE

GATE_LABELS={
    'physics_A1':'原物理版本 A1 七场景验收',
    'physics_A2':'原物理版本 A2 高峰比较',
    'final_models_A1':'最终模型 A1 七场景验收',
    'final_models_A2':'最终模型 A2 高峰比较',
    'consistent_symbolic_gain':'符号算子开发选择规则：各档不退化且总体改善',
    'execution_authority_revalidation':'执行许可修正后的开发复验',
    'strict_symbolic_gain_each_demand':'符号算子在每个开发流量档均严格改善',
    'strict_full_gain_each_demand':'完整模型在每个开发流量档均严格改善',
    'consistent_full_model_gain':'所选组合模型的开发选择规则',
    'complete_signal_search':'完整信号参数搜索',
    'max_pressure_development':'Max-Pressure 开发场景验收',
    'corrected_signal_runtime_equivalence':'信号轻量运行与完整记录一致',
    'training_controller_identical':'三种策略训练使用相同控制器源码',
    'nonempty_all_penetration_viable_domain':'存在满足原定义的全渗透率可行域',
    'official_ours_zero_icv_collisions':'正式比较中 CWM-DAG 的 ICV 碰撞为零',
    'official_full_grid_completion':'CWM-DAG 主网格全部车辆完成',
    'disjoint_audit_full_completion':'独立审计中 CWM-DAG 全部车辆完成',
    'Signal-Control_official_complete_collision_free':'Signal-Control 主网格全员完成、零碰撞、零车辆命令',
    'Max-Pressure_official_complete_collision_free':'Max-Pressure 主网格全员完成、零碰撞、零车辆命令',
    'official_full_penetration_dominance':'全 ICV 主网格两项效率均不劣于两种信号',
    'conformal_nominal_observed':'总体逐时刻经验覆盖率达到名义目标',
    'conformal_nominal_high_demand':'每个高流量档逐时刻覆盖率达到名义目标',
    'conformal_vehicle_unit_nominal':'总体车辆级覆盖率达到名义目标',
    'conformal_vehicle_unit_high_demand':'每个高流量档车辆级覆盖率达到名义目标',
    'latency_p99_under_200ms':'CWM-DAG 所有测量流量档的暖机后 P99 不超过 200 ms',
    'full_model_best_mean_efficiency':'完整模型两项总体效率均不劣于全部消融版本',
    'figures_verified_and_synced':'完整 13 图通过验证并同步',
    'official_transfer_and_cleanup':'正式运行复制校验与临时目录清理',
    'rl_contract_revision_provenance':'强化学习接口修订与归档证据一致',
}


def read(name):
    p=EVIDENCE/name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    protect_worker();wait_for_memory()
    integrity=read('stage12_integrity.json') or read('execution_progress.json') or {}
    master=read('trc_stage12_master_results.json');freeze=read('frozen_before_eval.json')
    lines=['# Stage 12 执行报告','',
        '正式名称为 CWM-DAG。本文只汇总已有证据，未完成检查不计为通过。',
        '',f'生成时间：{time.strftime("%Y-%m-%d %H:%M:%S %z")}。',
        '工作分支：`codex/trc-stage12-cwm-dag-20261130`。',
        '', '## 验收状态','', '| 检查 | 状态 |','|---|---|']
    if integrity.get('complete'):
        failed=[name for name,value in integrity.get('scientific_gates',{}).items() if value is not True]
        statement=('实验与图件流程已完成，全部列出的科学验收项通过。' if not failed else
            '实验与图件流程已完成，但仍有科学验收项未通过，不能宣称 Stage 12 全部达标。未通过项为 '+', '.join(failed)+'。')
        if not integrity.get('all_execution_requirements_passed'):
            statement+=' 全程资源与证据保护等执行要求也单独核查；未全部通过时，不能宣称全部任务达标。'
        lines.insert(4,statement)
    else:
        lines.insert(4,'Stage 12 尚未满足全部验收要求。下表区分已通过、未通过和未完成的项目；缺少图件或科学条件不成立时，不作全部完成声明。')
    for label,value in integrity.get('scientific_gates',{}).items():
        lines.append(f'| {GATE_LABELS.get(label,label)} | '+('通过' if value is True else '未通过' if value is False else '尚未完成')+' |')
    lines += ['', '## 物理修复与信号基线','',
        '控制器区分停在让行湾内的车辆和实际侵入行驶轨迹的车身。进入路口前及进入后均保留扫掠轨迹检查。拥挤时按队列与等待压力选择有限的兼容小车队，并保留车道顺序、已承诺车辆优先和可制动证明。',
        '', '原物理版本的七个 A1 场景均完成全部车辆，ICV 碰撞为零。八个 A2 场景在两个指标上均优于需求调优信号。Max-Pressure 检测范围修正后，八个高峰比较仍通过。最终模型的结果以 `pilot_a1_final_gate.json` 和 `pilot_a2_final_gate.json` 为准。',
        '', 'Signal-Control 在每个流量档评估 1280 组参数、两个独立种子，共 30,720 次运行。使用 3 秒黄灯和 1 秒全红。选择过程要求全部车辆到达且零碰撞，按全车辆时间损失最小选择。完整表见 `signal_tuning_table.json` 和 `.md`。',
        '', '修正后的 Max-Pressure 沿在线剩余路线读取 150 米检测区，避免仅检测 5–14 米长的末端分段。接收方向沿连续物理道路统计，在真实下游分岔处结束。72 个开发场景及 8 个高峰场景全部完成、零碰撞、零车辆命令。完整记录与轻量运行的配对指标一致。原始结果未覆盖，修订及训练依赖不变的证明见 `baseline_detector_amendment.json`。',
        '', 'VP-DFST 的现有实现采用冲突深度分组和每层共享虚拟放行时钟，并未复现原论文全部分布式反馈增益或稳定性证明。这一限制在 `src/baselines/trc_sota_controllers.py` 的实现说明中已明确。本文结果只对应当前冻结实现，不能把其运行失败直接外推为原论文完整方法的表现。DreamerV3-Actor 也仅指固定预训练 Actor 的迁移使用，不是本轮重新训练的完整 DreamerV3 系统。',
        '', '## 学习、校准与泛化边界','']
    fit=read('recalibration_fit.json')
    if fit:
        lines += ['| 模型 | 校准车辆数 | 偏移调整（秒） | 校准集车辆覆盖率 |','|---|---:|---:|---:|']
        for name,r in fit['models'].items():
            lines.append(f'| {name} | {r["n_vehicles"]} | {r["offset_delta_s"]:.6f} | {100*r["calibration_vehicle_coverage"]:.4f}% |')
        lines += ['', '权重保持原字节，调整只发生在分位数偏移。校准覆盖率不是独立审计结果。连续预测共享车辆和种子，不能把每个时刻视为独立样本；未观测到的穿越事件单独记为删失。']
    choice=read('operator_selection.json')
    if choice:
        search=json.loads((ROOT/choice['selected_search']).read_text());key=str(search['selected_candidate'])
        lines += ['',f'已匹配评估 {choice["assistant_budget"]} 个助手提出的表达式与 {choice["random_budget"]} 个随机表达式。所选结果来自 `{choice["selected_search"]}`。表达式经过 AST 检查，不使用车辆身份或离线结果在线控制。',
            '', '| 流量 | A3 等待减去 A5 等待（秒） | A3 时间损失减去 A5 时间损失（秒） |','|---|---:|---:|']
        for q,a in search['per_demand']['analytical'].items():
            b=search['per_demand'][key][q]
            lines.append(f'| {q} | {a["waiting_time"]-b["waiting_time"]:.6f} | {a["time_loss"]-b["time_loss"]:.6f} |')
        lines += ['', '开发选择规则为各流量档两个均值均不退化，且总体时间损失严格下降。满足该规则不等于每个流量档都有收益，更不等于独立测试已证明优越性。']
    training=read('rl_training_integrity.json')
    full=read('full_development_gate.json')
    if full:
        lines += ['',f'初始完整模型开发验收：{full["passed"]}。安全与完成率验收：{full["safety_and_completion"]}。相对 A3 的六档平均时间损失收益为 {full["mean_time_loss_gain_s"]:.6f} 秒。正值表示改善。即使总体均值改善，任何流量档退化仍不满足预登记的选择规则。']
    weights=read('wm_conservative_search_results.json')
    if weights:
        lines += ['', '世界模型影响权重的有限开发比较见 `wm_conservative_search_results.json`。这不是独立测试集结论。',
            '', '| 权重候选 | 全员完成且安全 | 每档不退化门槛 | 平均时间损失收益（秒） |', '|---|---|---|---:|']
        for r in weights['candidates']:
            lines.append(f'| {r["configuration"]["wm_seconds_weight"]} | {r["safety_and_completion"]} | {r["passed"]} | {r["mean_time_loss_gain_s"]:.6f} |')
    selected_full=read('full_development_selected_gate.json')
    if selected_full:
        lines += ['',f'所选完整模型开发门槛：{selected_full["passed"]}。实际运行配置与最终配置逐项一致。世界模型权重为 {selected_full["configuration"]["wm_seconds_weight"]}，只在分析式规划器已确认的改进方案之间排序。世界模型活动统计为 `{json.dumps(selected_full["world_model_activity"],ensure_ascii=False,sort_keys=True)}`。若未改变最终选择，不能把组合模型的收益单独归因于世界模型排序。',
            '', '| 流量 | A3 等待减去完整模型等待（秒） | A3 时间损失减去完整模型时间损失（秒） |','|---|---:|---:|']
        for q,a in selected_full['analytical_per_demand'].items():
            b=selected_full['per_demand'][q]
            lines.append(f'| {q} | {a["waiting_time"]-b["waiting_time"]:.6f} | {a["time_loss"]-b["time_loss"]:.6f} |')
    if training:
        lines += ['', '| 算法 | 训练回合 | 所有回合全员完成 | ICV 碰撞 | 全部碰撞 |','|---|---:|---|---:|---:|']
        for name,r in training['algorithms'].items():
            lines.append(f'| {name} | {r["episodes"]} | {r["all_completed"]} | {r["icv_collisions"]} | {r["total_collisions"]} |')
        lines += ['', '三种策略使用相同控制器源码，HDV 命令为零。训练中的失败没有删除。24 回合是指定预算，不构成收敛证明。']
    rl_revision=read('rl_contract_revision.json')
    if rl_revision:
        retirement=read('rl_contract_retirement.json')
        lines += ['', '强化学习动作接口另外进行了一次修正。旧接口每步把正延迟加在新的自由流到达时间上，可能反复推迟同一辆车。现在使用控制器中已有的首次准入时间作为固定参考，使有限延迟能够真正到期。控制器源码、安全证书和非强化学习方法的有效配置均未改变。',
            '', '在独立种子 2201 的配对诊断中，相同 SAC 权重使用旧接口完成 108/137 辆车，使用有限延迟接口完成 137/137 辆车，两次 ICV 碰撞均为零。该结果证明接口语义存在问题，不能把旧失败当成 SAC 算法本身的证据。',
            '', f'修正前的 {len(retirement["retired_rl_runs"])} 次强化学习比较与 {len(retirement["prior_training_completion_sha256"])} 个训练回合单独归档。保留的 {len(retirement["retained_completion_sha256"])} 次其他运行逐项核对完成记录哈希。PPO、MAPPO、SAC 均重新训练 24 回合，再进行 36 次独立开发验证；四种强化学习方法在重新冻结后重新评估。',
            '', '修正源于先前评估暴露的问题，因此重跑属于明确披露的回归验证，不能称为从未接触的保留测试。独立配置比较、诊断、归档、验证和重新冻结见 `rl_contract_revision.json` 及其引用文件。']
        validation=read('rl_contract_validation.json')
        lines += ['', '| 固定策略开发验证 | 场景数 | 所有场景全员完成 | ICV 碰撞 | 未完成场景数 |',
            '|---|---:|---|---:|---:|']
        for method,row in validation['methods'].items():
            lines.append(f'| {method} | {row["scenarios"]} | {row["all_completed"]} | {row["icv_collisions"]} | {len(row["incomplete"])} |')
        lines += ['', '验证文件中的 integrity_passed 只表示输入、源码和记录一致，不能理解为所有策略都完成了全部车辆或没有碰撞。验证后未重新选择检查点，也未根据这些结果继续训练。']
    lines += ['', '## 正式评估与图件','']
    if master:
        regime=master['regime']
        boundary=(f'实测全渗透率共同可行上界为 {regime["Q_crit"]} veh/h。' if regime['Q_crit'] is not None else
            '未建立全渗透率共同可行域，Q_crit 不存在于本次测试网格。不能据此绘制所要求的全渗透率可行域 Fig. 6。')
        lines += [f'正式网格包含 144 个场景，5 种方法共 720 次运行。{boundary}边界只按测试网格定义，不在网格之间插值。',
            '',f'第二部分包含 {len(master["benchmark_cases"])} 个配对场景。完整可行域、全渗透率子集和高需求子集分别归档。',
            '', '同一批正式种子用于确定可行域和域内比较，因此统计结果属于条件描述性比较。保留全生成车辆分母；未完成车辆的已观测延误是下界，不作为已完成旅行时间。']
        for group,title in [('sota','域内方法比较'),('ablation','域内消融比较')]:
            lines += ['', f'### {title}', '',
                '| 方法 | 全车辆等待（秒） | 全车辆时间损失（秒） | ICV 碰撞 | 未完成场景数 |',
                '|---|---:|---:|---:|---:|']
            for method in master['method_groups'][group]:
                rows=master['scenarios'][method];values=master['tables'][method]['Overall']['All']
                label=master['display_labels'].get(method,method)
                lines.append(f'| {label} | {values["waiting_time"]:.6f} | {values["time_loss"]:.6f} | {sum(r["icv_collisions"] for r in rows)} | {sum(r["completion_pct"]<100 for r in rows)} |')
        reference={tuple(r['case']):r for r in master['scenarios']['A5_CPDAG_NRCE_LLM6']}
        equal=sum(all(r['groups']['All'][key]==reference[tuple(r['case'])]['groups']['All'][key]
            for key in ('waiting_time','time_loss')) for r in master['scenarios']['CWM-DAG'])
        baseline=master['tables']['A3_CPDAG_NRCE_DefaultOp']['Overall']['All']['time_loss']
        full=master['tables']['CWM-DAG']['Overall']['All']['time_loss']
        lines += ['', f'A5 与完整模型在 {equal}/{len(reference)} 个配对场景的全车辆等待和时间损失上完全相同。完整模型相对 A3 的总体平均时间损失改善为 {baseline-full:.6f} 秒。数值上的并列最优不等于额外世界模型排序已证明增益，也不能把两种子条件比较外推为稳定的总体优势。']
    else:
        lines.append('统一主表仍需等待完整延迟测试。已完成的比较矩阵、主网格和独立审计分别保留，不能把这些部分完成状态写成 Stage 12 全部验收通过。')
        review=read('completed_benchmark_review.json')
        if review:
            lines += ['', '12 方法比较与 8 行消融已经完成，逐项结果见 [已完成比较矩阵](completed_benchmark_review.md)，来源哈希见同名 JSON。未完成车辆仍计入分母，延误仅为观测下限。']
        regime=read('m1_regime_summary.json')
        if regime and regime['Q_crit'] is None:
            lines += ['', '720 次主网格运行已经完成，但原定义下不存在全渗透率共同可行域。所要求的 Fig. 6 缺少成立的数据条件，因此不绘制该图，也不把其余图件当作完整 13 图同步。']
    counterexample=read('early_all_penetration_counterexample.json')
    if counterexample:
        lines += ['', '最低流量档已经出现不满足全渗透率效率支配的实测反例。800 veh/h、20% 渗透率、两个固定种子的结果如下。碰撞差异同时列出，不能用安全改善替代预先要求的效率门槛。',
            '', '| 方法 | 全车辆等待（秒） | 全车辆时间损失（秒） | 完成车辆 / 生成车辆 | ICV 碰撞 |',
            '|---|---:|---:|---:|---:|']
        for method,row in counterexample['means'].items():
            lines.append(f'| {method} | {row["waiting_time"]:.6f} | {row["time_loss"]:.6f} | {row["completed"]} / {row["generated"]} | {row["icv_collisions"]} |')
        lines += ['', '原始完成记录的哈希保存在 `early_all_penetration_counterexample.json`。该发现没有用于重新拟合控制器、模型或符号表达式，也没有改变三基线共同支配的定义。']
    movement=read('high_flow_movement_audit.json')
    if movement:
        lines += ['', '高流量左转另按行驶方向核查，防止总体均值掩盖局部延误。完整的三方法、八场景结果见 `high_flow_movement_audit.md` 和 `.json`。以下为任务点名的两个全 ICV 场景。',
            '', '| 场景 | N_L 平均时间损失（秒） | S_L 平均时间损失（秒） | 左转最大等待（秒） |',
            '|---|---:|---:|---:|']
        for row in movement['records']:
            if row['method']!='CWM-DAG' or row['case'] not in ([2800,1.,73],[3000,1.,42]):continue
            groups=row['movements'];maximum=max(r['waiting_time']['maximum'] for name,r in groups.items() if name.endswith('_L'))
            lines.append(f'| {row["case"][0]}, seed {row["case"][2]} | {groups["N_L"]["time_loss"]["mean"]:.3f} | {groups["S_L"]["time_loss"]["mean"]:.3f} | {maximum:.3f} |')
        lines += ['', '该核查包含全部生成车辆。有限场景中的全部完成不等于对任意流量和任意种子的无饥饿证明。']
    retired=read('first_grid_retirement.json')
    if retired:
        lines += ['',f'第一次冻结后的网格完成了 {retired["completed_runs"]}/720 次运行，另有 {len(retired["interrupted"])} 次运行有序中断。所有完成及中断记录均保留在 `outputs/stage12_trc_final/superseded_pre_guard_authority_scan/`。这些记录不混入第二轮最终表。',
            '', '首次网格在 1800 veh/h 和 2200 veh/h 暴露了执行状态矛盾：实时物理保护已经要求停车，但记录仍声明当前可以进入路口，因而触发原有连续停车检查。修正只在进入路口前的物理停车期间撤销当前通行许可，并恢复原生路权；速度上限、进入路口后的保护和监控阈值全部保留。两例完整模型诊断恢复全部 342 辆车完成，ICV 碰撞为零。',
            '', '三种强化学习策略在修正源码上重新完成训练，既有校准偏移和符号表达式保持固定，并重新比较 A3、A5 和完整模型的 36 次开发运行。第二轮是明确披露的回归验证，不能称为完全未接触的测试集。版本迁移及源文件证明见 `guard_authority_revision.json`。']
        revised=read('guard_authority_development_gate.json')
        if revised:
            lines += ['', '| 修正后流量 | A5 等待收益（秒） | A5 时间损失收益（秒） | 完整模型等待收益（秒） | 完整模型时间损失收益（秒） |',
                '|---|---:|---:|---:|---:|']
            for q,baseline in revised['per_demand']['A3_CPDAG_NRCE_DefaultOp'].items():
                values=[baseline[k]-revised['per_demand'][m][q][k]
                    for m in ('A5_CPDAG_NRCE_LLM6','CWM-DAG') for k in ('waiting_time','time_loss')]
                lines.append('| '+q+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    audit=read('conformal_audit_s12.json')
    if audit:
        occ=audit['pooled_vehicle_coverage']['occupancy']['Overall']['empirical_coverage']
        ncf=audit['pooled_vehicle_coverage']['ncf_joint']['Overall']['empirical_coverage']
        lines += ['', f'独立审计的总体车辆覆盖率为占用预测 {100*occ:.3f}%、NCF 联合上下文 {100*ncf:.3f}%。各流量档分别核查；总体达标不能替代高流量档达标。图 10 同时显示总体值和 2000–3000 veh/h 的实测范围，该范围不是置信区间。']
        lines += ['', '独立覆盖率审计按车辆统计，与校准时每辆车取最大残差的单位一致。NCF 联合结果要求同一辆车在原生和受控因果上下文中的合格预测均覆盖。某辆车已出现一次失败，即使还有删失预测，也保留为已知失败。',
            '', '| 模型与流量 | 已确定车辆数 | 已知失败 | 未确定车辆数 | 车辆覆盖率 | 名义目标 |',
            '|---|---:|---:|---:|---:|---:|']
        for key,label in [('occupancy','Occupancy'),('ncf_joint','NCF joint')]:
            for flow,row in audit['pooled_vehicle_coverage'][key].items():
                value=row['empirical_coverage'];display='无可用标签' if value is None else f'{100*value:.3f}%'
                lines.append(f'| {label}, {flow} | {row["observed_vehicles"]} | {row["known_failed_vehicles"]} | {row["censored_vehicles"]} | {display} | {100*row["nominal_lower_bound_coverage"]:.1f}% |')
        lines += ['', '逐时刻覆盖率、删失情况下的上下界以及不适用预测的数量均保存在审计 JSON 中。没有使用这些独立审计结果重新调节分位数。单个流量档的经验覆盖率低于名义目标时，按实测结果记为未通过，不用总体均值替代。']
    figure=read('figures_v8/verification.json')
    lines += ['', '13 幅图的数值、版面、字体、矢量输出和同步状态以 `figures_v8/verification.json` 为准。Fig. 8 是按公开规则选取的优势展示窗口，不代表平均效果；优先展示满足全部条件的 PPO 对照，找不到时才使用 FCFS-AIM。地图与曲线使用相同空间范围，车辆朝向及道路覆盖逐车验证。Fig. 9 选择冻结需求中出发时刻均不早于 300 秒、相差不超过 3 秒的首个合格共同冲突对，并要求四种方法均完整观察到两车穿越且车辆最终无碰撞、无传送地完成。该到达批次规则不按相对延误或速度筛选。',
        '',f'当前图件验证与同步记录：{json.dumps({k:figure.get(k) for k in ("passed","synced")} if figure else None,ensure_ascii=False)}。',
        '', '## 资源与历史保护','',
        '早期诊断调度发生过一次并发上限超限，已中止额外诊断进程并更换统一准入锁。原始资源记录与事件保留，不能宣称整个历史过程百分之百符合资源上限。正式冻结后的资源记录另行审核，见 `resource_audit_current.json`。',
        '', '两个先导权重比较因定位到候选准入问题而中止。第二次退出时线程池曾启动两个迟到进程，源码修改与这些已退役的开发进程短暂重叠。该批全部结果排除于选择，完成与失败记录均保留，详情见 `wm_admission_retirement.json`。后续受限候选研究重新登记完整源码哈希。',
        '', '历史证据目录使用初始文件大小和纳秒修改时间清单复核。这是元数据核对，不冒称逐文件内容哈希证明。新运行在临时目录执行，复制后核对 SHA-256，并清理临时文件。',
        '', '未修改英文主稿、中文完整主稿或 Word 文稿。正式冻结记录明确披露：按任务要求，42/73 已用于先前物理试验；信号调优、校准、符号搜索和策略训练使用独立种子。',
        '', '## 参考依据','',
        '- Varaiya (2013), Max-pressure control: https://doi.org/10.1016/j.trc.2013.08.014',
        '- SUMO traffic lights: https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html',
        '- FHWA signal timing reference: https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter6.htm',
        '- SUMO vehicle position conventions: https://sumo.dlr.de/docs/TraCI/Vehicle_Value_Retrieval.html','']
    if figure and figure.get('passed'):
        lines += ['## 图件入口','', '| 图 | 矢量版本 | 预览 |','|---|---|---|']
        for index,name in enumerate(figure['outputs'],1):
            base='../outputs/stage12_trc_final/figures_v8/'+name
            lines.append(f'| Fig. {index} | [PDF]({base}.pdf) | [PNG]({base}.png) |')
        lines.append('')
    partial=read('figures_v8/partial_verification.json')
    if partial and partial.get('passed'):
        lines += ['## 未构成完整套件的图件审阅入口','',
            '以下仅为已有图件的技术核验结果。Fig. 6 因没有全渗透率可行域而未生成，因此不是 13 图全部通过，也没有同步到论文或作者目录。',
            '', '| 图 | 矢量版本 | 预览 |','|---|---|---|']
        for name in partial['outputs']:
            number=name.split('_',1)[0].replace('fig','')
            base='../outputs/stage12_trc_final/figures_v8/'+name
            lines.append(f'| Fig. {number} | [PDF]({base}.pdf) | [PNG]({base}.png) |')
        lines.append('')
    resource=read('resource_audit_current.json')
    if resource:
        official=resource['official_after_freeze']
        lines += ['## 资源采样补充','',
            f'全历史采样的最低可用内存为 {resource["minimum_available_kb"]:,} kB。当前冻结后的采样审计通过状态为 {official["passed"]}，记录了 {len(official["violations"])} 条异常采样。',
            '', '启动前的内存等待检查与运行期间的持续余量是两件事。运行期间系统可用内存曾低于 48,000,000 kB；该系统总量也受本任务之外的内存使用影响，不能仅凭总量变化确定原因。外部分发监控在低于 54,000,000 kB 时暂停新任务分发，回升到 62,000,000 kB 才恢复。已有仿真继续运行，冻结源码与参数没有改变。事件与暂停记录见 `dispatch_memory_backpressure_amendment.json` 和 `dispatch_memory_pauses.jsonl`。',
            '', '该措施不能抹去此前的异常，也不能据此宣称本轮持续内存余量全部达标。','']
        if resource.get('evaluation_phases'):
            lines += ['| 评估阶段 | 采样数 | 最低可用内存（kB） | 异常采样数 | 全部采样符合要求 |',
                '|---|---:|---:|---:|---|']
            for phase in resource['evaluation_phases']:
                lines.append(f'| {phase["name"]} | {phase["samples"]} | {phase["minimum_available_kb"]} | {len(phase["violations"])} | {phase["passed"]} |')
            lines += ['', '最新冻结时间只界定最后一个阶段，不覆盖或取代已经完成的主网格阶段。是否满足全程要求，仍以全历史与各阶段记录共同判断。','']
        reserve=read('remaining_memory_reserve_amendment.json')
        if reserve:
            lines += [f'后续域内比较进一步把暂停分发阈值提前到 {reserve["pause_below_kb"]:,} kB，恢复阈值为 {reserve["resume_at_kb"]:,} kB，为已经启动的高流量任务预留更多空间。该外部调度调整没有改变冻结运行输入。','']
        parallel=read('parallel_conformal_dispatch.json')
        if parallel:
            lines += ['强化学习比较接近结束后，独立审计使用空余计算资源，与剩余传统基线并行执行。两批共享全局并发准入锁；总调度器暂时等待以防重复分发，随后恢复。模型、控制器和审计种子均未改变，见 `parallel_conformal_dispatch.json`。','']
        if read('remaining_dispatch_completion_release.json'):
            lines += ['域内比较的 598 次运行全部结束、临时目录清空后，停止外部分发监控并释放调度器完成收尾。该监控未与后续单进程延迟测量并行运行，见 `remaining_dispatch_completion_release.json`。','']
        if read('isolated_resume_registration.json'):
            lines += ['单进程延迟测试期间，可用内存再次跌破门槛。2800 veh/h 的 VTL-Phase 测试收到有序中断信号，部分证据保留且临时目录清空。恢复调度改为可用内存连续 30 秒达到 56,000,000 kB 才启动；低于 54,000,000 kB 暂停分发，低于 51,000,000 kB 提前有序中断当前自有仿真。完成的测试继续复用，中断项使用相同冻结输入重跑。该外部监控不改变完整仿真时段或暖机后计时定义。注册和事件分别见 `isolated_resume_registration.json`、`isolated_resume_events.jsonl`。','']
        if read('latency_auxiliary_overlap_retirement.json'):
            lines += ['复查发现 Fig. 7 辅助绘图与 1600、2000 veh/h 的两次 Max-Pressure 计时短暂重叠。两次记录均已单独归档并从正式计时中排除，使用相同输入重新测量；此决定依据时间戳，而非延迟数值。见 `latency_auxiliary_overlap_retirement.json`。','']
    transfer=read('transfer_cleanup_audit.json')
    if transfer:
        lines += ['## 复制与临时目录审计','',
            f'正式网格、域内新增比较、独立审计、延迟和本轮训练共核对 {sum(transfer["observed_runs"].values())} 次运行。复制校验记录及临时目录清理检查通过状态为 {transfer["passed"]}。另外重新计算了 {transfer["critical_file_checks"]} 项关键结果文件哈希。',
            '', '大型轨迹文件采用运行时的复制与无损压缩证明，未冒称收尾时重新读取了每个大型文件。完整范围、逐运行记录和异常见 `transfer_cleanup_audit.json`。','']
    (EVIDENCE/'trc_stage12_final_report.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
