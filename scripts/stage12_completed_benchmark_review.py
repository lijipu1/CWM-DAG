"""Publish completed comparison outcomes while isolated latency is pending."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_benchmark import EVIDENCE,case_name,sha,write
from scripts.stage12_m2_metrics import SOTA,ABLATIONS,ALIASES


def main():
    protect_worker();wait_for_memory()
    plan=json.loads((EVIDENCE/'m2_plan.json').read_text())
    frozen=json.loads((EVIDENCE/'frozen_before_eval.json').read_text())
    results={};sources={}
    for method in (*SOTA,*ABLATIONS):
        target=ALIASES.get(method,method)
        if target in results:results[method]=results[target];continue
        total=dict(scenarios=0,generated=0,completed=0,incomplete_scenarios=0,
            icv_collisions=0,total_collisions=0,hdv_commands=0,waiting_sum=0.,time_loss_sum=0.)
        for case in plan['evaluation']:
            path=EVIDENCE/'m2_metrics'/case_name(case)/(target+'.json')
            row=json.loads(path.read_text());assert row['case']==case
            assert row['controller_sha256']==frozen['controller_sha256']
            sources[str(path.relative_to(ROOT))]=sha(path)
            group=row['groups']['All'];total['scenarios']+=1
            total['generated']+=group['n'];total['completed']+=group['completed']
            total['incomplete_scenarios']+=group['completed']!=group['n']
            total['icv_collisions']+=row['icv_collisions'];total['total_collisions']+=row['collisions']
            total['hdv_commands']+=row['hdv_control_commands']
            total['waiting_sum']+=group['waiting_time_sum'];total['time_loss_sum']+=group['time_loss_sum']
        total['all_waiting_s']=total['waiting_sum']/total['generated']
        total['all_time_loss_s']=total['time_loss_sum']/total['generated']
        results[method]=total
    payload=dict(benchmark_matrix_complete=True,full_stage12_complete=False,
        pending=['Complete isolated latency','Unified master record','Final figure verification'],
        cases=plan['evaluation'],results=results,source_sha256=sources,
        frozen_before_eval_sha256=sha(EVIDENCE/'frozen_before_eval.json'),analysis_sha256=sha(__file__),
        limitations='Full generated population retained. Unfinished delays are observed lower bounds. This completed-matrix review is not the final unified master and does not assert all scientific gates passed.')
    write(EVIDENCE/'completed_benchmark_review.json',payload)
    lines=['# 已完成比较矩阵','',
        '此表只汇总已完成的比较记录，不代表 Stage 12 全部验收通过。未完成车辆的延误为观测下限，不能直接当作更优效率。','']
    for name,methods in [('12 方法比较',SOTA),('8 行消融',ABLATIONS)]:
        lines += ['## '+name,'','| 方法 | 完成车辆 / 生成车辆 | 未完成场景 | ICV 碰撞 | 全部碰撞 | 全车等待（秒） | 全车时间损失（秒） |','|---|---:|---:|---:|---:|---:|---:|']
        for method in methods:
            r=results[method]
            lines.append(f'| {method} | {r["completed"]} / {r["generated"]} | {r["incomplete_scenarios"]} | {r["icv_collisions"]} | {r["total_collisions"]} | {r["all_waiting_s"]:.6f} | {r["all_time_loss_s"]:.6f} |')
        lines.append('')
    (EVIDENCE/'completed_benchmark_review.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
