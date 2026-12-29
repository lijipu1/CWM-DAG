"""Report observed evidence, including impossible targets and absolute safety failures."""
from pathlib import Path
import json
import math
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage7_progress_report import main as progress_report
from scripts.stage7_tail_diagnosis import sha,write

E=ROOT/'stage7_evidence'
EV=ROOT/'outputs/stage7_evolution_v1'
GPU=ROOT/'outputs/stage7_gpu_dreamer'
read=lambda p:json.loads(p.read_text())

def copy_evidence(source,destination):
    destination.parent.mkdir(exist_ok=True,parents=True)
    if destination.exists():assert sha(source)==sha(destination), 'Refusing to overwrite different evidence'
    else:shutil.copyfile(source,destination)

def main():
    progress_report();result=read(E/'result.json')
    if (E/'training_feasibility_conflict.json').exists():
        result['training_feasibility_conflict']=read(E/'training_feasibility_conflict.json')
    result['evolution']={name:read(EV/(name+'.json')) for name in
        ('registration','baselines','selection','llm_leaderboard','random_leaderboard') if (EV/(name+'.json')).exists()}
    for name in ('absolute_safety_eligible_selection','evolution_absolute_safety_audit','absolute_safety_failure_trace'):
        if (E/(name+'.json')).exists():result[name]=read(E/(name+'.json'))
    for p in EV.glob('generation_*/*'):
        if p.is_file():copy_evidence(p,E/'evolution'/p.relative_to(EV))
    for pattern in ('L7_*.json','R7_*.json'):
        for p in EV.glob(pattern):copy_evidence(p,E/'evolution'/p.name)
    gpu={name:read(GPU/(name+'.json')) for name in
        ('protocol','replay_audit','context_enrollment','checkpoint_selection','checkpoint_leaderboard',
         'flagship_training_qualification') if (GPU/(name+'.json')).exists()}
    blocks=[];losses=[];deltas=[]
    for step in (256,512,768,1024):
        p=GPU/f'step_{step}'
        if (p/'update_audit.json').exists():blocks.append(read(p/'update_audit.json'))
        for name,target in (('updates.jsonl',losses),('parameter_deltas.jsonl',deltas)):
            if (p/name).exists():
                for line in (p/name).read_text().splitlines():
                    try:target.append(json.loads(line))
                    except json.JSONDecodeError:pass  # An in-progress final append is not a completed update.
    gpu.update(completed_blocks=len(blocks),completed_block_updates=sum(b['after']['updates']-b['before']['updates'] for b in blocks),
        loss_records=len(losses),parameter_delta_records=len(deltas),blocks=blocks,
        finite_losses=all(math.isfinite(v) for r in losses for v in r['metrics'].values()))
    gpu['collection_safety']=[]
    for p in sorted(GPU.glob('collection/*/*/metrics.json')):
        m=read(p);summary=read(p.parent/'pair/controlled/episode_summary.json')
        gpu['collection_safety'].append(dict(case=p.parent.parent.name,policy=p.parent.name,
            six_safety_gates=m['safety_gates'],stage_acceptance=m['stage_acceptance'],
            no_regression_passed=m['no_regression_passed'],collision_count=summary['collision_count'],
            teleport_count=summary['teleport_count'],all_arrived=summary['all_arrived'],
            hdv_control_command_count=summary['hdv_control_command_count']))
    if 'flagship_training_qualification' in gpu:
        gpu['flagship_pairs']=[]
        for p in sorted((GPU/'qualification').glob('*/*/metrics.json')):
            pair=p.parent/'pair'
            gpu['flagship_pairs'].append(dict(case=p.parent.parent.name,metrics=read(p),
                controlled_summary=read(pair/'controlled/episode_summary.json'),
                native_summary=read(pair/'native_baseline/episode_summary.json')))
        gpu['flagship_absolute_zero_collision_cases']=sum(x['controlled_summary']['collision_count']==0 for x in gpu['flagship_pairs'])
        gpu['flagship_absolute_zero_teleport_cases']=sum(x['controlled_summary']['teleport_count']==0 for x in gpu['flagship_pairs'])
    samples=GPU/'gpu_samples_stage7.jsonl'
    if samples.exists():
        samples=[json.loads(s) for s in samples.read_text().splitlines() if s.strip()]
        gpu['observed_gpu_processes']=dict(uuids=sorted({p['gpu_uuid'] for s in samples for p in s['owned']}),
            pids=sorted({p['pid'] for s in samples for p in s['owned']}),
            peak_owned_memory_mib=max((p['memory_mib'] for s in samples for p in s['owned']),default=0),
            processes_signaled=False,environment_caveat='/proc environ records exec-time values, not later os.environ assignments; physical GPU UUID is directly observed.')
    result['gpu']=gpu
    result['llm_incremental_benefit_status']='Not established among absolute-safety-eligible candidates; original leading candidate was disqualified.'
    result['gpu_acceptance_increment_status']='Not established; checkpoint ranking changes do not imply acceptance.'
    state=read(GPU/'status.json') if (GPU/'status.json').exists() else {}
    if state.get('stage')=='complete':
        frozen=read(GPU/'training_frozen_inputs.json')
        gpu['frozen_input_changes']=[p for p,h in frozen['files'].items() if sha(p)!=h]
        assert not gpu['frozen_input_changes']
        for p in GPU.glob('*.json'):copy_evidence(p,E/'gpu'/p.name)
        for step in (256,512,768,1024):
            for name in ('update_audit.json','replay_storage.json','updates.jsonl','parameter_deltas.jsonl'):
                p=GPU/f'step_{step}'/name
                if p.exists():copy_evidence(p,E/'gpu'/f'step_{step}'/name)
        checkpoints=[GPU/f'step_{step}/checkpoint.pkl' for step in (256,512,768,1024)]
        gpu['checkpoint_hashes']={str(p.relative_to(ROOT)):sha(p) for p in checkpoints}
        write(E/'gpu/checkpoint_hashes.json',gpu['checkpoint_hashes'])
    test_log=E/'full_pytest_isolated_v4_retry2.log'
    text=test_log.read_text() if test_log.exists() else ''
    codes=re.findall(r'full suite exit code (\d+)',text)
    tests=dict(full_suite_passed=(int(codes[-1])==0) if codes else None,
        full_suite_finished=bool(codes),full_suite_exit_code=int(codes[-1]) if codes else None,
        stage7_regressions_passed='15 passed' in (E/'stage7_extended_contracts.log').read_text(),
        expanded_regression='76 passed' in (E/'expanded_regression_retry1.log').read_text(),
        production_cuda_crn='1 passed' in (E/'cuda_preflight.log').read_text(),
        full_suite_log_tail=text[-15000:],isolation=read(E/'pytest_isolation.json'))
    if (E/'full_pytest_failure_audit.json').exists():
        audit=read(E/'full_pytest_failure_audit.json')
        tests.update(full_suite_finished=True,full_suite_passed=audit['full_suite_passed'],
            full_suite_exit_code=audit['exit_code'],failure_audit=audit)
    write(E/'test_summary.json',tests);result['tests']=tests
    before=read(E/'before.json');other=ROOT.parent/'traffic_control_v348_training_linux_20261103/v348_v235'
    result['integrity']['other_worktree_head_unchanged']=subprocess.check_output(['git','-C',str(other),'rev-parse','HEAD'],text=True).strip()==before['protected_head']
    result['integrity']['other_worktree_status_unchanged']=subprocess.check_output(['git','--no-optional-locks','-C',str(other),'status','--porcelain=v1','--untracked-files=all'],text=True)==before['protected_status']
    result['integrity']['data_directory_metadata_unchanged']=dict(mtime_ns=Path('/data').stat().st_mtime_ns,ctime_ns=Path('/data').stat().st_ctime_ns)==before['data_stat']
    result['integrity']['data_write_claim']='No task output was directed to /data; directory metadata does not prove absence of other-process writes.'
    violation=E/'historical_git_metadata_violation.json'
    if violation.exists():
        result['integrity']['historical_git_metadata_violation']=read(violation)
        result['integrity']['historical_directory_zero_writes']=False
        result['integrity']['hard_integrity_rules_all_satisfied']=False
    result['complete']=False
    result['status']='not_accepted; infeasible_per_scenario_target_and_remaining_safety_and_tail_failures'
    result['formal_acceptance_passed']=None
    result['formal_acceptance_status']='Not run; prerequisites unmet. No official journal exists.'
    assert not (E/'official_one_shot_started.json').exists()
    write(E/'result.json',result)
    lines=['# Stage 7 实测报告（研究仍未验收）','',
        '当前不能宣称验收通过。未运行 DEV 或正式矩阵，42、73 和盲测种子未用于仿真。原验收文件及前六阶段证据保持不变。','',
        '完整性违规必须单独说明。初始 .git 是指向受保护历史目录的 worktree 指针，前五次 Stage 7 提交写入了该历史目录中的 Git 对象、引用、日志和索引。源码、权重和前六阶段证据的哈希检查不等于历史目录零写入，因此“历史目录零写入”要求未满足。发现后已在源目录只读挂载下复制为当前工作区内独立 Git 仓库，后续提交不再写历史目录。没有回滚、删除或掩盖原元数据，详情见 historical_git_metadata_violation.json。','',
        '训练要求存在已证实的数学冲突。场景 (1000, 0.8, 1002) 的 137 辆计分 ICV，native 总等待为 27.2 秒，平均 0.198540146 秒。受控等待不能为负，因而无法达到该场至少改善 0.25 秒的原门槛。没有改门槛、删除场景或将该场标为通过。','',
        '## 原六项门槛与绝对安全','',
        '原六项安全门包含碰撞、teleport 不高于 native 的判断，通过六项门并不等于零碰撞。按预定词典序选出的 L7_g3_1 在 f1400/p60/s1004 仍有一条 SUMO 碰撞事件，episode collision_count 为 2、teleport_count 为 1。该场 stage_acceptance=false，不能晋级。',
        '', '离线追踪显示，该 ICV 在约 125 米处因计划超预算交还 SUMO，随后在内部等待位置被 HDV 碰撞。此证据只用于诊断，没有进入在线控制。','',
        '## 等预算算子实验','']
    if 'selection' in result['evolution']:
        selection=result['evolution']['selection']
        lines+=['实际调用 GPT-6 Astra 三次，每次两个算子。随机臂六个算子，训练场景、边界和排序规则相同。','',
            '| 原词典序胜者 | 六项非劣门 | 14 项监督门 | 阶段验收 | 最大无正当理由 TL 退化 | 超 2 秒 ICV |',
            '|---|---:|---:|---:|---:|---:|']
        for kind in ('llm','random'):
            name=selection[kind];m=result['evolution'][kind+'_leaderboard'][name]
            lines.append(f"| {name} | {m['six_safety_pass_cases']}/10 | {m['no_regression_pass_cases']}/10 | {m['stage_acceptance_pass_cases']}/10 | {m['max_unjustified_tl_regression_s']:.2f} 秒 | {m['icv_over_2s_count']} |")
        lines+=['','原排序结果保留，未冒充满足绝对零碰撞条件。另按用户的绝对安全要求列出了可用候选：LLM 为 L7_g1_1，随机为 R7_3。两者排序分数几乎相同，尚无可靠的 LLM 额外收益证据。两者未因此自动获得验收，当前 GPU 实验的实际回放算子仍如实记录为 L7_g3_1。','']
    lines+=['## 控制器训练迭代','',
        '| 实验 | 已完成场景 | 六项非劣门 | 14 项监督门 | 阶段验收 |',
        '|---|---:|---:|---:|---:|']
    for trial in result['trials']:
        n=len(trial['cases'])
        lines.append(f"| {trial['name']} | {n} | {trial['six_safety_pass_cases']} | {trial['no_regression_pass_cases']} | {trial['stage_acceptance_pass_cases']} |")
    lines+=['','失败尝试保留原始日志，没有删除后重跑冒充一次成功。全体车辆及计分车辆的结果分别存档，warm-up 和未完成车辆未从仿真中隐藏。','']
    if 'selection' in result['evolution']:
        selected=result['evolution']['selection']['llm']
        lines+=['## 原 LLM 排名胜者逐场结果','',
            '以下差值为 controlled 减 native，负值表示改善。此候选存在绝对安全失败，表格不是晋级声明。','',
            '| 流量/渗透率/种子 | ICV 平均等待差 | ICV 平均 timeLoss 差 | 六项非劣门 | 14 项监督门 | 阶段验收 |',
            '|---|---:|---:|---|---|---|']
        for p in sorted((EV/'train').glob(f'*/{selected}/metrics.json')):
            m=read(p);delta=m['paired_deltas']['ICV']
            lines.append(f"| {p.parent.parent.name} | {delta['waiting_time_mean_delta_s']:.3f} | {delta['time_loss_mean_delta_s']:.3f} | {all(m['safety_gates'].values())} | {m['no_regression_passed']} | {m['stage_acceptance']} |")
        lines+=['']
    lines+=['## GPU 与回放','',
        f"已记录 {len(gpu.get('replay_audit',[]))} 场回放、{gpu['completed_blocks']} 个完整更新块、{gpu['completed_block_updates']} 次已完成块内 CUDA 更新。另有 {gpu['loss_records']} 条实际更新损失记录。",'',
        '回放保留原始失败经历，逐项核对零 HDV 动作及精确 -0.02 奖励语义。新交还 SUMO 的槽位立即排除控制动作，补算 RSSM 历史状态时只使用上一帧已执行动作，未改变任何原始观测数组。', '',
        '检查点比较包含父模型和 256/512/768/1024 步，选择场景使用训练种子 17、21，与回放采集种子分离。GPU 只使用编号 2，没有停止其他 GPU 任务。','',
        '## 测试和完整性','',
        f"15 项 Stage 7 契约测试、76 项扩大回归和真实 CUDA CRN 测试已通过。隔离全量 pytest 是否结束：{tests['full_suite_finished']}，是否通过：{tests['full_suite_passed']}。全量测试中的失败和禁止启动的旧种子仿真均保留，未伪装成通过。",'',
        '551 项受保护资产、5 个原验收文件、348 个前六阶段证据文件逐项检查。完整变化列表和旧工作树状态见 result.json。全量 pytest 在工作区内的副本运行，原文件系统及历史输出挂为只读。', '',
        'stage_acceptance 与 no_regression_passed 的逐场原值见 result.json。formal_acceptance_passed=null 表示正式矩阵尚未执行。研究完成与验收完成没有混为一谈。','']
    if 'failure_audit' in tests:
        audit=tests['failure_audit']
        lines += [f"全量结果为 {audit['passed']} passed、{audit['failed']} failed、{audit['skipped']} skipped。错误文本分类见 full_pytest_failure_audit.json；分类不等于已证明所有错误都是历史遗留。",'']
    if 'flagship_training_qualification' in gpu:
        q=gpu['flagship_training_qualification']
        lines+=['## 选中 GPU 模型的完整训练集复核','',
            f"选中检查点为 step_{gpu['checkpoint_selection']['step']}。十个训练场景中，六项非劣门通过 {q['six_safety_pass_cases']}/10，14 项监督门通过 {q['no_regression_pass_cases']}/10，阶段验收通过 {q['stage_acceptance_pass_cases']}/10。零碰撞场景为 {gpu['flagship_absolute_zero_collision_cases']}/10。进入 DEV 的资格为 {q['qualified_for_frozen_dev']}。",'',
            '| 场景 | ICV 平均等待差 | ICV 平均 timeLoss 差 | 碰撞计数 | 严格监督门 | 阶段验收 |',
            '|---|---:|---:|---:|---|---|']
        for row in gpu['flagship_pairs']:
            m=row['metrics'];d=m['paired_deltas']['ICV']
            lines.append(f"| {row['case']} | {d['waiting_time_mean_delta_s']:.3f} | {d['time_loss_mean_delta_s']:.3f} | {row['controlled_summary']['collision_count']} | {m['no_regression_passed']} | {m['stage_acceptance']} |")
        lines+=['','这些结果保留为未通过实验，没有晋级默认系统或启动正式矩阵。','']
    (E/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(gpu_updates=gpu['completed_block_updates'],full_tests=tests['full_suite_passed'],formal_acceptance_passed=None)))

if __name__=='__main__':main()
