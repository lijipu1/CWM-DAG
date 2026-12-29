"""Render every tuned tuple and both seed outcomes into the requested ledger."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    folder=ROOT/'stage12_evidence'
    data=json.loads((folder/'signal_tuning_table.json').read_text())
    assert data['complete'] and len(data['trials'])==15360 and len(data['selected'])==12
    lines=['# Stage 12 全部信号配时试验','',
        '每个流量档位使用 1280 组参数和两个独立调参种子，共 30720 次试验。固定渗透率为 60%。',
        '仅在两个种子都全部到达且零碰撞时，按两个种子的全体车辆平均时间损失选优。',
        '绿灯参数顺序为 min T、min L、max T、max L、max-gap，单位均为秒。黄灯 3 秒，全红 1 秒。','']
    for q in range(800,3001,200):
        best=data['selected'][str(q)]
        lines += [f'## {q} veh/h','',f'选中编号 {best["index"]}，参数 {best["parameters"]}，平均时间损失 {best["mean_time_loss"]:.6f} s。','',
            '| 编号 | 参数 | 2101 到达/生成 | 2102 到达/生成 | 碰撞 2101/2102 | 平均损失 s | 合格 |',
            '|---:|---|---:|---:|---:|---:|---|']
        for r in data['trials']:
            if r['flow']!=q:continue
            a,b=r['runs']
            lines.append(f'| {r["index"]} | {r["parameters"]} | {a["completed"]}/{a["generated_population"]} | {b["completed"]}/{b["generated_population"]} | {a["total_collisions"]}/{b["total_collisions"]} | {r["mean_time_loss"]:.6f} | {"是" if r["eligible"] else "否"} |')
        lines.append('')
    (folder/'signal_tuning_table.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
