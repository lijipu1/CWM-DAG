"""Publication delivery report; never converts missing runs into successful ones."""
from pathlib import Path
import sys,json,re
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import EVIDENCE,OUT,SOTA,ABLATIONS,CASES,case_name,sha,write

def summary(path):
    text=path.read_text(errors='replace')
    lines=[l for l in text.splitlines() if re.search(r'\d+ (?:passed|failed|skipped).* in ',l)]
    result=lines[-1].strip('= ') if lines else '尚无结束汇总；不能标成通过'
    return result+(' [已中止，非完整通过]' if 'KeyboardInterrupt' in text else '')

def main():
    d=json.loads((EVIDENCE/'trc_master_results.json').read_text());a=json.loads((EVIDENCE/'manuscript_audit.json').read_text())
    assert d['complete'] and d['latency'] and a['passed']
    o=d['tables']['Ours']['Overall'];v=d['tables']['VTL-Phase']['Overall'];n=d['tables']['NonCoop-Rule']['Overall'];f=d['tables']['FCFS-AIM']['Overall'];abl=d['tables']['A5_CPDAG_NRCE_LLM6']['Overall'];no=d['tables']['A_NoOccWM']['Overall']
    rows=[]
    for m in SOTA:
        g=d['tables'][m]['Overall'];rows.append(f"|{m}|{g['ICV']['waiting_time']:.3f}|{g['ICV']['time_loss']:.3f}|{g['rolling_pct']:.2f}|{g['critical_conflicts']}|{g['icv_collisions']}|{g['completion_pct']:.2f}|")
    train=[]
    for m in ('PPO','MAPPO','SAC'):
        logs=[json.loads(p.read_text()) for p in sorted((EVIDENCE/'rl_training'/m).glob('episode_*.json'))]
        assert len(logs)==24 and all(x['cuda_visible_devices']=='2' for x in logs)
        train.append(f"|{m}|24|{sum(x['decision_steps'] for x in logs)}|{logs[-1]['updates']}|{sha(EVIDENCE/'rl_training'/m/'checkpoint.pkl')}|")
    counts={m:sum((OUT/case_name(c)/m/'complete.json').exists() for c in CASES) for m in SOTA if m not in ('NonCoop-Rule','CGC-Statutory','Ours')}
    counts.update({m:sum((OUT/case_name(c)/m/'complete.json').exists() for c in CASES) for m in ABLATIONS if m not in ('A0_CGC_Statutory','A6_Full_Ours')})
    assert all(counts[m]==(30 if m=='A_NoOccWM' else 36) for m in counts)
    inputs=[]
    for method in counts:
        for case in CASES:
            directory=OUT/case_name(case)/method
            if not (directory/'complete.json').exists():continue
            result=json.loads((directory/'complete.json').read_text())
            route=directory/'pair/demand/traffic.rou.xml';generation=directory/'pair/demand/traffic_generation_summary.json'
            assert sha(route)==result['route_sha256']
            assert sha(generation)==result['generation_summary_sha256']
            assert result['vehicle_manifest_identity']['passed'] and result['collision_check_junctions']
            inputs.append({'case':case,'method':method,'route_sha256':result['route_sha256'],'generation_summary_sha256':result['generation_summary_sha256'],'vehicle_manifest_identity':result['vehicle_manifest_identity']})
    assert len(inputs)==462
    write(EVIDENCE/'evaluation_input_audit.json',{'passed':True,'episodes':len(inputs),'inputs':inputs})
    before=json.loads((EVIDENCE/'before.json').read_text());changed=[p for p,h in before['tracked_sha256'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
    assert not changed,changed
    frozen=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())
    frozen_changed=[p for p,h in frozen['files'].items() if not Path(p).exists() or sha(p)!=h]
    assert not frozen_changed,frozen_changed
    write(EVIDENCE/'integrity_final.json',dict(original_tracked_files=len(before['tracked_sha256']),changed=changed,stage8_frozen_inputs_checked=len(frozen['files']),stage8_frozen_inputs_changed=frozen_changed,baseline_commit=before['commit'],frozen_manifest_sha256=sha(ROOT/'stage8_evidence/frozen_before_eval.json'),new_evaluation_counts=counts,all_route_and_vehicle_manifest_checks=True,hdv_control_commands=sum(g['Overall']['hdv_control_commands'] for g in d['tables'].values())))
    tests={p.name:summary(p) for p in EVIDENCE.glob('tests_*.log')}
    write(EVIDENCE/'test_summary.json',tests)
    text=f'''# Stage 9 TRC 实验与稿件交付报告

基线提交 `{before['commit']}`，开发分支 `codex/cp-dag-reciprocal-llm-20261125`。本报告的数值来自 `trc_master_results.json`，不以预期结论替代实际结果。

## 已执行工作

- 10 个主比较方法及 8 个消融显示行，均有 36 个官方场景的数据。A0、A6 是明确缓存别名，NoOcc 在六个全 ICV 场景复用 A6。
- 新增正式比较回合共 {sum(counts.values())} 个，另外保留 36 个 VTL 原验收首次尝试、72 个真实强化学习训练回合，以及 24 个独立延迟剖析回合。
- 每个新增验证回合核对冻结路线 SHA256、生成摘要及完整车辆身份清单。所有方法的 HDV 控制命令均为零，均启用路口碰撞检测。
- PPO、MAPPO、SAC 使用物理 GPU 2。未停止共租 GPU 进程，未使用盲测种子，未在线读取 native 轨迹。
- 8 张正式图均提供 300 DPI PNG 和矢量 PDF。英文 LaTeX、编译 PDF 与完整中文稿由同一主结果文件生成数值块。

NonCoop-Rule 的完整含义是 Uncontrolled Statutory Rule-Following。即使 p=1，车辆仍独立使用车载跟驰与法定让行规则，不进行 V2V/V2I 路权协商。

## 主比较结果

|方法|ICV等待 s|ICV time loss s|滚动通过 %|临界冲突|ICV参与碰撞|完成率 %|
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Ours 相对 NonCoop-Rule 的平均等待降低 {o['ICV']['waiting_time_reduction_pct']:.2f}%，time loss 降低 {o['ICV']['time_loss_reduction_pct']:.2f}%。但 FCFS-AIM 的均值更低，且 Ours 仍有 {o['icv_collisions']} 次 ICV 参与碰撞，不能写成所有指标全面领先或零风险。

A6 相对 A5 的平均 time loss 差值为 {o['ICV']['time_loss']-abl['ICV']['time_loss']:+.6f} s，等待差值为 {o['ICV']['waiting_time']-abl['ICV']['waiting_time']:+.6f} s。潜在评分器没有显示具有实质幅度的额外平均收益。移除占用模型使平均 time loss 变化 {no['ICV']['time_loss']-o['ICV']['time_loss']:+.6f} s，ICV 参与碰撞变化 {no['icv_collisions']-o['icv_collisions']:+d} 次，临界冲突变化 {no['critical_conflicts']-o['critical_conflicts']:+d} 次。不能将其写成已证明独立安全收益。本套消融没有单独移除 NCF，不能声称已独立量化 NCF 的贡献。

## 训练证据

|算法|真实回合|0.4 s决策步|梯度更新|最终检查点 SHA256|
|---|---:|---:|---:|---|
{chr(10).join(train)}

每回合奖励、actor/critic 损失、熵、参数 L2 范数和每次更新指标见 `rl_training/`。SAC 完成 1536 次 CUDA 更新。PPO/MAPPO 的更新次数由四轮完整 rollout 更新决定，不使用执行规格中的近似决策数代替实测数。DreamerV3-Actor 实际运行 bundled episode 255 学习 actor，未冒充新训练算法。A6 保留 Stage 8 选择的父检查点，目录名 Finetuned 不代表适配已取得额外收益。

## VTL 诊断及其他解释边界

VTL 原始效率监督器会在虚拟红灯等待时触发不必要等待、饥饿或死锁等事件。首次尝试完整保存在 `outputs/stage9_trc_benchmark/terminated_attempts/`。另行诊断保留原阈值并记录失败，但继续效率及死锁失败后的仿真；物理安全停止条件仍保留。它不是原验收通过结果，不能与完全相同监督终止语义混称。

VTL 诊断完成率为 {v['completion_pct']:.2f}%，未完成 {v['All']['unfinished']} 辆，其中未发车 {v['All']['unspawned']} 辆。成本按完整需求分母保存，删失成本只是观测下界。低冲突计数也可能来自较少通行暴露，不能自动解释为安全优势。后期诊断把完整失败快照保存在独立磁盘文件、在内存中仅保留索引，以减少重复存储；阈值、返回事件和完整诊断内容均保留。

- FCFS-AIM、VP-DFST 是共同接口下的文献启发适配，不宣称完整复现原作者软件。Mirheli 2018 的动态规划研究没有被误标为 VTL 原始算法。
- MAPPO actor 每层仅使用允许邻域的原始 token，测试覆盖跨层信息泄漏。运行回报归一化不冒称完整 PopArt。
- 滚动通过基于 0.2 s 轨迹采样，并要求与冻结几何路径一致且连续覆盖冲突区。路径改变、缺帧和未完成均不计入成功，不能证明连续时间速度下界。修正前的缓存保存在 metrics_superseded_passage_v1/，修正不改变原仿真及其他指标。四幅配对轨迹选例规则另见 `figure3_selection.json`。
- Wilcoxon 使用 36 对场景，主要九次比较分别作 Holm 校正；只有两个独立路线种子，不能将其视为 36 个独立随机种子。
- 碰撞按参与者类型分类；HDV–HDV 不等于已经证明因果外生。
- 原有安全与尾部验收仍未全部通过。论文中的四个命题均限定前提，不冒称全局最优、零碰撞或实际逐车不退化。

## 稿件与自动核验

英文词数 {a['english_words']}，摘要 {a['abstract_words']} 词，中文汉字数 {a['chinese_characters']}。Highlights 长度为 {a['highlight_characters']}。46 条真实核验文献中，45 条为同行评审成果，PPO 原始文献明确标成技术报告。全部引文键、图文件、环境和花括号通过检查，数值块与主 JSON 精确一致。

作者、单位、通讯邮箱、基金、CRediT 和利益冲突尚未由真实作者提供，采用匿名审阅稿与待确认声明。稿件已完成正文和版面制作，但正式投稿前仍需作者确认这些信息及科学结论。

## 测试记录

'''+ '\n'.join(f'- `{k}`：{v}' for k,v in sorted(tests.items()))+f'''

最终 `tests_full.log` 对应 Stage 1–9 的完整变更测试范围，并加入共用 CGC 与 native handback 回归。范围由 Stage 1 起始提交到冻结 Stage 8 的 Git 差异逐项生成，共 21 个文件，见 `tests_stage1_9_manifest.json` 和 JUnit 记录 `tests_stage1_9.xml`。原有测试文件没有修改。

两次额外全库尝试并非全部完成，不能称为全库 pytest 通过。第一次包含旧版 45 场景长时集成回归，保存在 `tests_full_attempt_including_legacy_integration.log`。第二次在旧容量测试反复启动额外 25 场景校准时中止，已执行部分为 1800 通过、59 失败、1 跳过，见 `tests_full_attempt_legacy_capacity.log`。59 项失败中，38 项缺历史 replay 或审计材料，11 项旧容量脚本给出 high=0 并触发原有顺序校验，3 项为旧 RuleController 断言，2 项为旧几何测试 mock 缺属性，1 项为历史摘要缺 CLI 版本，4 项为 exFAT 文件名或符号链接限制。这 4 项已在 ext4 临时目录重跑；其余失败未通过修改原测试或降低阈值消除。详情见 `legacy_test_failure_analysis.json`。

## 完整性与复现

原有 {len(before['tracked_sha256'])} 个跟踪文件和 Stage 8 的 {len(frozen['files'])} 个冻结输入逐字节 SHA256 未变。未写入禁止目录。环境、源码、配置与新策略权重标识见 `environment_and_inputs.json`；新增源代码最终哈希在交付时记录，历史 Stage 8 输入保持原冻结证据。

主要入口：`scripts/stage9_benchmark.py`、`scripts/stage9_metrics.py`、`scripts/stage9_latency.py`、`scripts/stage9_generate_trc_figures.py`、`scripts/stage9_build_manuscripts.py`、`scripts/stage9_verify_manuscript.py`。重建图文应先确认主 JSON 的 complete 为 true，然后运行后三个图文脚本。现有正式回合与检查点可复用，不应覆盖后重新训练并沿用旧结果表。
'''
    (EVIDENCE/'report.md').write_text(text)
    print('Report written; original tracked hashes unchanged.')
if __name__=='__main__':main()
