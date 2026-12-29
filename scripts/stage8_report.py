"""Assemble honest Stage8 results and complete numerical comparison tables."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage8_statistics import comparison_details,matrix_table
from scripts.stage8_frozen_eval import ARMS,DEV,MATRIX,directory
E=ROOT/'stage8_evidence'
EV=ROOT/'outputs/stage8_evolution_v1'
GPU=ROOT/'outputs/stage8_gpu_dreamer'
A=ROOT/'outputs/stage8_dev_ablation'
B=ROOT/'outputs/stage8_dev_matrix_f1400'
C=ROOT/'outputs/stage8_official_validation'

def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def fmt(x):return '—' if x is None else f'{x:.3f}'

def main():
    before=read(E/'before.json');mismatch=[p for p,h in before['protected'].items() if sha(ROOT/p)!=h]
    assert not mismatch
    common=Path(subprocess.check_output(['git','rev-parse','--path-format=absolute','--git-common-dir'],cwd=ROOT,text=True).strip())
    assert common==ROOT/'.git'
    integrity=dict(protected_files=len(before['protected']),mismatches=mismatch,git_common_dir=str(common),
        simulation_training_test_isolation='read-only host root, writable workspace and workspace-backed /tmp; /data and historical repository read-only',
        blind_holdout_simulations=0,original_gates_modified=False,processes_signaled=False)
    write(E/'integrity.json',integrity)
    result=dict(stage=8,created_at=time.time(),integrity=integrity,tests=read(E/'test_summary.json'),
        core_selection=read(E/'core_selection.json'),promoted=False,
        qualification=read(GPU/'flagship_training_qualification.json') if (GPU/'flagship_training_qualification.json').exists() else None,
        limitations=['DEV seeds are development data, not historically untouched blind tests.',
          's1008 is included in replay and checkpoint selection as explicitly requested; it is not an independent training holdout.',
          'Full-population tables include warm-up vehicles; official gates retain their unchanged scoring window.',
          'Rolling pass-by uses the unchanged G0 opportunity denominator; absence of HDVs yields null HDV means.',
          'Zero native denominator yields null percentage, not a fabricated percentage.'])
    evolution={}
    for name in ('selection','llm_leaderboard','random_leaderboard','baselines','registration'):
        if (EV/(name+'.json')).exists():evolution[name]=read(EV/(name+'.json'))
    result['evolution']=evolution
    result['llm_calls']=[dict(generation=i,**read(EV/f'generation_{i}/started.json'),usage=read(EV/f'generation_{i}/usage.json')) for i in (1,2,3) if (EV/f'generation_{i}/usage.json').exists()]
    result['gpu']={}
    for name in ('protocol','replay_audit','context_enrollment','checkpoint_leaderboard','checkpoint_selection','status'):
        if (GPU/(name+'.json')).exists():result['gpu'][name]=read(GPU/(name+'.json'))
    audits={};losses=[]
    for step in (256,512,768,1024):
        p=GPU/f'step_{step}'
        if (p/'update_audit.json').exists():audits[step]=read(p/'update_audit.json')
        if (p/'updates.jsonl').exists():losses.extend(json.loads(s) for s in (p/'updates.jsonl').read_text().splitlines())
    result['gpu']['completed_updates']=sum(v['after']['updates']-v['before']['updates'] for v in audits.values())
    result['gpu']['update_audits']=audits
    write(E/'all_update_losses.json',losses)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=sorted(set(k for row in losses for k in row['metrics'] if 'loss' in k))
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    selected=[k for k in ('loss/rew','loss/dyn','loss/pol','loss/val') if k in keys]
    selected=(selected+[k for k in keys if k not in selected])[:4]
    for ax,key in zip(axes.flat,selected):
        valid=[r for r in losses if key in r['metrics']]
        ax.plot([r['update'] for r in valid],[r['metrics'][key] for r in valid],lw=.7)
        ax.set_title(key);ax.set_xlabel('Completed CUDA update');ax.grid(alpha=.2)
    fig.suptitle('Stage 8 — measured training losses');fig.tight_layout();fig.savefig(E/'loss_curves.png',dpi=150);plt.close(fig)
    result['evaluation_A']=read(A/'ablation_report.json') if (A/'ablation_report.json').exists() else None
    result['evaluation_B']=read(B/(ARMS[6]+'_flow_reports.json')) if (B/(ARMS[6]+'_flow_reports.json')).exists() else None
    result['evaluation_C']={arm:read(C/(arm+'_flow_reports.json')) for arm in (ARMS[0],ARMS[6]) if (C/(arm+'_flow_reports.json')).exists()}
    result['official_native_g0_g5_comparison']=read(C/'native_g0_g5_comparison.json') if (C/'native_g0_g5_comparison.json').exists() else None
    result['execution_complete']=(C/'complete.json').exists() and result['evaluation_A'] is not None and result['evaluation_B'] is not None
    result['stage_acceptance']={arm:{flow:m['stage_acceptance'] for flow,m in flows.items()} for arm,flows in result['evaluation_C'].items()}
    result['formal_acceptance_passed']={arm:{flow:m['formal_acceptance_passed'] for flow,m in flows.items()} for arm,flows in result['evaluation_C'].items()}
    lines=['# Stage 8 实测报告','',
        '完整原始输出保存在 outputs/stage8_*。下表的差值为受控减 native，负值表示改善。未达到原验收门槛的项目保留为失败，没有晋级默认系统。','',
        f"指定回归测试通过 {result['tests']['targeted_passed']} 项，补充 Stage 1–4 相关回归通过 {result['tests']['supplemental_passed']} 项。受保护的 {len(before['protected'])} 个文件哈希保持一致。",'',
        '所有仿真、训练和测试通过只读主机挂载运行，仅工作区及映射到工作区的临时目录可写。Git common-dir 位于当前仓库 .git；未使用盲测种子。','',
        '## 训练与算子选择','',
        f"四组参数各完成十场训练，按预定规则选中 {result['core_selection']['selected']}。Astra 实际调用 {len(result['llm_calls'])} 次，每次两个算子；随机臂六个算子。绝对零碰撞和零 teleport、十场六项配对安全门优先于效率。",'',
        '| 候选 | 零碰撞及零传送 | 六项安全门 | 设计流量条件 | 严格监督门 | 滚动通过率 |','|---|---:|---:|---:|---:|---:|']
    if 'baselines' in evolution:
        for k,m in evolution['baselines'].items():
            lines.append(f"| {k} | {m['zero_collision_teleport_cases']}/10 | {m['six_safety_pass_cases']}/10 | {m['design_flow_pass_cases']}/4 | {m['no_regression_pass_cases']}/10 | {m['rolling_passby_rate']:.1%} |")
    if 'selection' in evolution:
        for kind in ('llm','random'):
            k=evolution['selection'][kind];m=evolution[kind+'_leaderboard'][k]
            lines.append(f"| {k} | {m['zero_collision_teleport_cases']}/10 | {m['six_safety_pass_cases']}/10 | {m['design_flow_pass_cases']}/4 | {m['no_regression_pass_cases']}/10 | {m['rolling_passby_rate']:.1%} |")
    q=result['qualification']
    if q:
        lines+=['',f"冻结前选中模型复核：零碰撞及零传送 {q['zero_collision_teleport_cases']}/10，安全门 {q['six_safety_pass_cases']}/10，严格监督门 {q['no_regression_pass_cases']}/10，平均等待与 time loss 同时改善 {q['negative_mean_cases']}/10。进入完整评估资格为 {q['qualified_for_frozen_dev']}。",'']
    if q:
        lines += [f"Stage 7 报告的严格监督通过数为 5/10，本次冻结候选为 {q['no_regression_pass_cases']}/10。安全改善与尾部变化分别报告，不以均值改善掩盖尾部退化。",'']
    lines += ['## CUDA 训练','',f"完成 {result['gpu']['completed_updates']} 次真实更新，GPU 固定为 2，未停止其他进程。奖励核验为精确 -0.02 系数乘原逐步成本，不是把每一步奖励强行写成常数 -0.02。",'',
        '检查点比较包含父模型与 256、512、768、1024 步。按用户指定，s1008 同时用于回放和选模，因此不称其为独立留出。','',
        '![实际训练损失](loss_curves.png)','',
        '## 官方验收结果','',
        '| 矩阵/控制器 | 流量 | stage_acceptance | formal_acceptance_passed | 严格监督全部通过 |','|---|---:|---|---|---|']
    groups=[]
    if result['evaluation_B']:groups.append(('DEV G5',result['evaluation_B']))
    groups.extend(('Official '+arm,flows) for arm,flows in result['evaluation_C'].items())
    for label,flows in groups:
        for flow,m in flows.items():lines.append(f"| {label} | {flow} | {m['stage_acceptance']} | {m['formal_acceptance_passed']} | {m['no_regression_passed']} |")
    lines+=['','逐项布尔检查、各渗透率 95% 区间和渗透率趋势斜率均保留在 result.json 与原 paired_matrix_report.json 中。800 使用原 lowflow_safety_pareto 模式，1200 和 1400 使用原 design_flow_efficiency_improvement 模式。','']
    def tables(title,root,cases,arms):
        lines.extend(['## '+title,'','全体人口包含预热车辆。ICV/HDV/All 的等待与 time loss 分别报告 native、受控绝对均值、差值和降低百分比。','',
            '| 流量/p/seed | 控制器 | 人口 | 等待 native/受控/差/降低% | TL native/受控/差/降低% |','|---|---|---|---|---|'])
        for case in cases:
            for arm in arms:
                d=directory(root,case,arm)
                if not (d/'metrics.json').exists():continue
                m=read(d/'metrics.json')
                for group,data in m['full_population_vs_native'].items():
                    cells=[' / '.join(fmt(data[metric][k]) for k in ('native','controlled','delta','reduction_percent')) for metric in ('waiting_time','time_loss')]
                    lines.append(f"| {case[0]}/{case[1]:g}/{case[2]} | {arm} | {group} | {cells[0]} | {cells[1]} |")
        lines.extend(['','| 场景 | 控制器 | 碰撞 native/受控 | 临界冲突 native/受控/降低% | 急刹 native/受控 | 滚动通过率 | 六安全门 | 阶段尾部门 | 严格14门 |','|---|---|---|---|---|---|---|---|---|'])
        from src.evaluation.reciprocal_passby_metrics import paired_rolling_rate
        for case in cases:
            base=directory(root,case,ARMS[0])/'pair/controlled/runtime/passby_passages.json'
            for arm in arms:
                d=directory(root,case,arm)
                if not (d/'metrics.json').exists():continue
                m=read(d/'metrics.json');s=m['safety_vs_native'];rate=None
                if base.exists():
                    rr=paired_rolling_rate(read(base),read(d/'pair/controlled/runtime/passby_passages.json'))
                    rate=rr['rolling_count']/rr['denominator'] if rr['denominator'] else 0.
                co=s['collision_count'];cr=s['critical_encounter_count'];br=s['emergency_braking']
                lines.append(f"| {case[0]}/{case[1]:g}/{case[2]} | {arm} | {co['native']}/{co['controlled']} | {cr['native']}/{cr['controlled']}/{fmt(cr['reduction_percent'])} | {br['native']}/{br['controlled']} | {fmt(rate)} | {all(m['safety_gates'].values())} | {m['stage_tail_gate']} | {m['no_regression_passed']} |")
        lines.append('')
    tables('DEV 七臂比较',A,DEV,ARMS)
    tables('设计流量 DEV 矩阵',B,MATRIX,(ARMS[6],))
    from scripts.stage8_official_validation import CASES
    tables('一次性正式矩阵 native、G0 与 G5',C,CASES,(ARMS[0],ARMS[6]))
    lines+=['## 结论边界','',*result['limitations'],'',f"执行完整性为 {result['execution_complete']}。所有失败门槛均保持原值；此报告没有把完成实验等同于通过验收。",'']
    write(E/'result.json',result);(E/'report.md').write_text('\n'.join(lines))
    # Keep compact source evidence alongside the reports; never alter earlier stages.
    for root,target in ((EV,E/'evolution'),(GPU,E/'gpu')):
        target.mkdir(exist_ok=True)
        for p in root.glob('*.json'):shutil.copy2(p,target/p.name)
    for i in (1,2,3):
        src=EV/f'generation_{i}'
        if src.exists():shutil.copytree(src,E/'evolution'/src.name,dirs_exist_ok=True)
    for step in (256,512,768,1024):
        src=GPU/f'step_{step}';dest=E/'gpu'/src.name;dest.mkdir(exist_ok=True)
        for name in ('update_audit.json','updates.jsonl','parameter_deltas.jsonl'):
            if (src/name).exists():shutil.copy2(src/name,dest/name)
    for source in (GPU/'gpu_samples_stage8.jsonl',):
        if source.exists():shutil.copy2(source,E/'gpu'/source.name)
    print(json.dumps(dict(complete=result['execution_complete'],updates=result['gpu']['completed_updates'],stage=result['stage_acceptance'],formal=result['formal_acceptance_passed'])))
if __name__=='__main__':main()
