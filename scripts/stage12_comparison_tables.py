"""Author-ready comparison tables derived only from the frozen master record."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    source=EVIDENCE/'trc_stage12_master_results.json';data=json.loads(source.read_text());assert data['complete']
    regime=data['regime']
    boundary=(f'全渗透率共同优势区间上界为 {regime["Q_crit"]} veh/h。' if regime['Q_crit'] is not None else
        '本次测试网格未建立全渗透率共同优势区间，Qcrit 未定义。')
    regime_lines=['# Stage 12 运行区间','',f'完成 {len(data["block1"]["scenarios"])}/720 次正式运行。',
        '',boundary,'',
        '阈值采用两个固定种子的全生成车辆加权均值，要求全部完成、CWM-DAG 无 ICV 碰撞，并与三个主基线比较。只报告测试网格，不作插值。','',
        '| Q (veh/h) | 等待时间阈值 | 联合阈值 |','|---:|---:|---:|']
    def threshold(value):return '未建立' if value is None else f'{100*value:.0f}%'
    for q in range(800,3001,200):
        regime_lines.append(f'| {q} | {threshold(regime["p_W_star"][str(q)])} | {threshold(regime["p_joint_star"][str(q)])} |')
    regime_markdown=EVIDENCE/'m1_regime_summary.md'
    regime_markdown.write_text('\n'.join(regime_lines)+'\n')
    target=OUT/'tables';target.mkdir(exist_ok=True);payload={}
    for name,domain in data['domain_summaries'].items():
        lines=[f'# {name}','',f'Paired scenarios: {domain["scenario_count"]}. Full generated populations retained. Unfinished delays are observed lower bounds.','',
            '| Method | All waiting (s) | All time loss (s) | Completion (%) | ICV collisions |',
            '|---|---:|---:|---:|---:|']
        rows=[]
        if domain.get('empty'):lines.append('No tested scenarios belong to this domain.')
        else:
            for m in data['method_groups']['sota']:
                selected={tuple(c) for c in domain['benchmark_cases']}
                runs=[r for r in data['scenarios'][m] if tuple(r['case']) in selected]
                n=sum(r['groups']['All']['n'] for r in runs)
                row=dict(method=m,waiting_time=sum(r['groups']['All']['waiting_time_sum'] for r in runs)/n,
                    time_loss=sum(r['groups']['All']['time_loss_sum'] for r in runs)/n,
                    completion_pct=100*sum(r['groups']['All']['completed'] for r in runs)/n,
                    icv_collisions=sum(r['icv_collisions'] for r in runs),generated_population=n)
                rows.append(row)
                lines.append(f'| {m} | {row["waiting_time"]:.3f} | {row["time_loss"]:.3f} | {row["completion_pct"]:.3f} | {row["icv_collisions"]} |')
        payload[name]=rows;(target/(name+'.md')).write_text('\n'.join(lines)+'\n')
    cases=data['domain_plan']['evaluation_high_demand'];cells=sorted({tuple(c[:2]) for c in cases})
    established=data['regime']['Q_crit'] is not None
    domain_note=('Only observed viable penetrations above the all-penetration boundary are included.' if established else
        'No all-penetration boundary was established. This table therefore covers threshold-qualified penetration cells across the tested grid; low-demand rows must not be described as high-demand evidence.')
    title='High-demand crossover' if established else 'Measured penetration crossover'
    lines=[f'# {title} comparison for Section 5.2','',
        domain_note+' Each row pools the same two seeds by generated vehicle count. The manuscript has not been edited.','',
        '| Demand (veh/h) | Penetration (%) | Method | All waiting (s) | All time loss (s) | Completion (%) | ICV collisions |',
        '|---:|---:|---|---:|---:|---:|---:|'];rows=[]
    for q,p in cells:
        for m in data['method_groups']['sota']:
            runs=[r for r in data['scenarios'][m] if r['case'][:2]==[q,p]];assert len(runs)==2
            n=sum(r['groups']['All']['n'] for r in runs)
            row=dict(flow=q,penetration=p,method=m,
                waiting_time=sum(r['groups']['All']['waiting_time_sum'] for r in runs)/n,
                time_loss=sum(r['groups']['All']['time_loss_sum'] for r in runs)/n,
                completion_pct=100*sum(r['groups']['All']['completed'] for r in runs)/n,
                icv_collisions=sum(r['icv_collisions'] for r in runs),generated_population=n)
            rows.append(row);lines.append(f'| {q} | {p*100:.0f} | {m} | {row["waiting_time"]:.3f} | {row["time_loss"]:.3f} | {row["completion_pct"]:.3f} | {row["icv_collisions"]} |')
    if not cells:lines.append('No high-demand crossover cells satisfy the registered criteria.')
    (target/'section_5_2_high_demand_comparison.md').write_text('\n'.join(lines)+'\n')
    payload['high_demand_cells']=rows
    write(EVIDENCE/'comparison_tables.json',dict(master_sha256=sha(source),analysis_sha256=sha(__file__),
        regime_markdown_sha256=sha(regime_markdown),numeric_payload=payload,
        files_sha256={str(p.relative_to(ROOT)):sha(p) for p in target.glob('*.md')}))


if __name__=='__main__':main()
