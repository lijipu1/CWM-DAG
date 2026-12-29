"""Publication figures from the frozen original experiment, with source data."""
import argparse
from collections import defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.surrogate_safety import GeometryPETCalculator

plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11.5,'axes.unicode_minus':False,
                     'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
COLORS=('#747F8D','#007C91')


def save(fig,out,name):
    for ext in ('png','svg','pdf'):
        fig.savefig(out/f'{name}.{ext}',dpi=260,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def illustration(matrix):
    scene=matrix/'penetration_100/seed_73'
    pairs={r['vehicle_id']:r for r in csv.DictReader((scene/'paired_vehicle_deltas.csv').open(encoding='utf8'))}
    tr={a:defaultdict(list) for a in ('native_baseline','controlled')}
    inside=defaultdict(list)
    for a in tr:
        for r in csv.DictReader((scene/a/'vehicle_trajectory.csv').open(encoding='utf8')):
            if r['vehicle_id'] not in pairs:continue
            d=r['distance_to_stop_line']; isinside=r['inside_target_junction']=='True'
            if not (isinside or d and 0<=float(d)<=150):continue
            for k in ('simulation_time','speed','x','y','lane_position'):r[k]=float(r[k])
            tr[a][r['vehicle_id']].append(r)
            if a=='controlled' and isinside:inside[r['simulation_time']].append(r)
    candidate=defaultdict(list)
    for t,rr in inside.items():
        for x,y in itertools.combinations(rr,2):
            if x['turn']=='S' and y['turn']=='L':x,y=y,x
            if x['turn']!='L' or y['turn']!='S':continue
            if {x['approach'],y['approach']} not in ({'N','S'},{'E','W'}):continue
            ids=(x['vehicle_id'],y['vehicle_id'])
            candidate[ids].append(t)
    calc=GeometryPETCalculator(movement_map=json.loads((ROOT/'data/metadata/movement_map.json').read_text()),
         conflict_matrix=json.loads((ROOT/'data/metadata/junction_82_conflict_matrix.json').read_text()),
         net_path=ROOT/'data/sumo/chongqing_full.net.xml')
    eligible=[]
    for ids,tt in candidate.items():
        mins=[min(r['speed'] for r in tr['controlled'][vid]) for vid in ids]
        if min(mins)<2 or len(tt)<2:continue
        pet,ev=calc.pair_pet(*ids,trajectories=tr['controlled'],vehicle_lengths={v:5 for v in ids},vehicle_widths={v:1.8 for v in ids})
        if pet is None or pet<2:continue
        gain=-sum(float(pairs[v]['time_loss_delta']) for v in ids)
        if gain<=0:continue
        # A transparent illustrative selection; not an independent efficacy sample.
        eligible.append((gain,ids,tt,mins,pet,ev))
    if not eligible:raise RuntimeError('No eligible left-turn / opposing-through example')
    gain,ids,tt,mins,pet,ev=max(eligible,key=lambda x:(x[0],x[1]))
    evidence={'scene':'penetration_100/seed_73','vehicle_ids':ids,'minimum_zone_speeds_mps':mins,
              'geometry_pet_seconds':pet,'geometry_pet_evidence':ev,'shared_inside_times':tt,
              'paired_results':{v:pairs[v] for v in ids},'eligible_count':len(eligible),
              'selection':'Offline illustration: opposing left/through, both min zone speed >=2 m/s, >=2 joint internal samples, geometry PET >=2 s, positive paired loss improvement; largest summed loss improvement. Not an independent test or close-pass guarantee.'}
    return tr, evidence


def make_figures(metrics,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads(metrics.read_text(encoding='utf8'))
    rows=m['penetrations']; seeds=m['seeds']; x=np.arange(6); labels=[str(r['penetration']) for r in rows]
    fig,axs=plt.subplots(2,2,figsize=(8.4,6.7),layout='constrained')
    specs=[('icv_waiting_time','(a) ICV 平均等待时间','s'),('icv_time_loss','(b) ICV 平均时间损失','s'),
           ('left_icv_time_loss','(c) 左转 ICV 平均时间损失','s'),('icv_stop_rate','(d) ICV 协调区停车车辆比例','%')]
    for ax,(key,title,unit) in zip(axs.flat,specs):
        for a,off,color,label in [('native',-.19,COLORS[0],'原生对照'),('controlled',.19,COLORS[1],'协同控制')]:
            k=f'{key}_{a}'+('_pct' if key=='icv_stop_rate' else '')
            yy=[r[k] for r in rows]
            ax.bar(x+off,yy,.36,color=color,label=label)
            for i,p in enumerate([r['penetration'] for r in rows]):
                vals=[r[k] for r in seeds if r['penetration']==p]
                ax.scatter([i+off-.045,i+off+.045],vals,s=17,c='white',edgecolors='#222',linewidths=.65,zorder=4)
        ax.set(title=title,xlabel='目标 ICV 渗透率 / %',ylabel=unit,xticks=x,xticklabels=labels,ylim=(0,None))
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axs[0,0].legend(frameon=False,ncol=2)
    fig.supxlabel('柱：两个种子等权均值；空心点：种子 42、73 的实际值。',fontsize=10)
    save(fig,out,'fig99_1_efficiency')

    fig,axs=plt.subplots(3,2,figsize=(8.4,9.0),layout='constrained')
    specs=[('critical_encounter_count','(a) 去重风险相遇数'),('critical_ttc_conflict_count','(b) TTC < 3 s 相遇数'),
           ('critical_pet_conflict_count','(c) PET < 2 s 相遇数'),('critical_drac_conflict_count','(d) DRAC > 3 m/s² 相遇数'),
           ('emergency_deceleration_event_count','(e) 强减速度：a ≤ −4.4 m/s²'),('harsh_braking_event_count','(f) 急减速：a ≤ −3.0 m/s²')]
    for ax,(key,title) in zip(axs.flat,specs):
        for a,off,color,label in [('native',-.19,COLORS[0],'原生对照'),('controlled',.19,COLORS[1],'协同控制')]:
            vals=[r[f'{key}_{a}'] for r in rows]
            b=ax.bar(x+off,vals,.36,color=color,label=label)
            if key not in ('emergency_deceleration_event_count','harsh_braking_event_count'):
                ax.bar_label(b,fontsize=9,padding=2)
        ax.set(title=title,xlabel='目标 ICV 渗透率 / %',ylabel='次（两种子合计）',xticks=x,xticklabels=labels)
        ax.set_ylim(0,ax.get_ylim()[1]*1.12);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axs[0,0].set_ylim(0,125)
    axs[0,0].legend(frameon=False,ncol=2)
    fig.supxlabel('全体车辆，60 ≤ t < 660 s；强减速度沿用历史统计边界 a ≤ −4.4 m/s²。',fontsize=10)
    save(fig,out,'fig99_2_safety')

    fig,axs=plt.subplots(1,2,figsize=(8.4,4),layout='constrained')
    for key,label,marker in [('icv','ICV','o'),('all','全体车辆','s'),('hdv','HDV','^')]:
        yy=[r[f'{key}_time_loss_improvement_s'] if r[f'{key}_time_loss_improvement_s'] is not None else np.nan for r in rows]
        axs[0].plot(x,yy,marker=marker,label=label)
    axs[0].axhline(0,color='#333',lw=.8)
    axs[0].set(title='(a) 平均时间损失改善与 HDV 外部影响',ylabel='原生 − 协同 / s',xlabel='目标 ICV 渗透率 / %',xticks=x,xticklabels=labels)
    axs[0].legend(frameon=False);axs[0].grid(alpha=.2)
    axs[1].bar(x,[r['icv_tail_count'] for r in rows],color='#AD6846')
    for i,r in enumerate(rows):axs[1].text(i,r['icv_tail_count']+.4,str(r['icv_tail_count']),ha='center')
    axs[1].set(title='(b) ICV 单车原始尾部门槛超限数',ylabel='辆（两种子合计）',xlabel='目标 ICV 渗透率 / %',xticks=x,xticklabels=labels,ylim=(0,21))
    axs[1].grid(axis='y',alpha=.2);axs[1].set_axisbelow(True)
    fig.supxlabel('左：两种子等权均值；100% 无 HDV。右：等待增量 >2 s 或时间损失增量 >6.5 s。',fontsize=10)
    save(fig,out,'fig99_3_externality')

    tr,e=illustration(Path(m['matrix']));ids=e['vehicle_ids']
    (out/'left_turn_example.json').write_text(json.dumps(e,ensure_ascii=False,indent=2),encoding='utf8')
    source=[]
    for a in tr:
        source.extend({'arm':a,**r} for vid in ids for r in tr[a][vid])
    with (out/'left_turn_example.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(source[0]));w.writeheader();w.writerows(source)
    fig,axs=plt.subplots(1,2,figsize=(8.4,4.4),layout='constrained')
    for vid,color,label in zip(ids,('#007C91','#B26733'),('左转 ICV','对向直行 ICV')):
        rr=tr['controlled'][vid];internal=[r for r in rr if r['inside_target_junction']=='True']
        axs[0].plot([r['x'] for r in internal],[r['y'] for r in internal],color=color,lw=2,label=f"{label} ({rr[0]['movement_id']})")
        t=e['shared_inside_times'][len(e['shared_inside_times'])//2]
        r=next(r for r in rr if abs(r['simulation_time']-t)<1e-7)
        axs[0].scatter(r['x'],r['y'],s=60,color=color)
        for a,ls in [('controlled','-'),('native_baseline','--')]:
            rr=tr[a][vid]
            axs[1].plot([r['simulation_time'] for r in rr],[r['speed'] for r in rr],color=color,ls=ls,lw=1.7,
                         label=f'{label} / '+('协同' if a=='controlled' else '原生'))
    axs[0].set(xlabel='SUMO x / m',ylabel='SUMO y / m',title=f'(a) 实际路径（t={t:.1f} s）')
    axs[0].set_aspect('equal');axs[0].legend(fontsize=10,frameon=False);axs[0].grid(alpha=.2)
    axs[1].axhline(2,color='#777',ls=':',lw=1)
    axs[1].axvspan(min(e['shared_inside_times']),max(e['shared_inside_times']),color='#dbe6e8',alpha=.7)
    axs[1].set(xlabel='仿真时刻 / s',ylabel='实际速度 / (m/s)',title='(b) 同一对车辆的配对速度轨迹',ylim=(0,15))
    axs[1].legend(fontsize=9.5,ncol=1,frameon=False);axs[1].grid(alpha=.2)
    fig.supxlabel(f"100% ICV，种子 73；几何校验 PET = {e['geometry_pet_seconds']:.2f} s。阴影：两车同时位于路口内的采样范围。",fontsize=9)
    save(fig,out,'fig99_4_left_turn')

    net=ET.parse(ROOT/'data/sumo/chongqing_full.net.xml').getroot()
    junction=next(n for n in net.findall('junction') if n.get('id')=='82')
    cx,cy=float(junction.get('x')),float(junction.get('y'))
    fig,ax=plt.subplots(figsize=(7.5,5),layout='constrained')
    for edge in net.findall('edge'):
        for lane in edge.findall('lane'):
            pts=np.array([list(map(float,p.split(','))) for p in lane.get('shape','').split()])
            if len(pts)<2:continue
            if not ((pts[:,0].min()<cx+165) and (pts[:,0].max()>cx-165) and (pts[:,1].min()<cy+125) and (pts[:,1].max()>cy-125)):continue
            ax.plot(pts[:,0]-cx,pts[:,1]-cy,color='#c9cdd1',lw=5,solid_capstyle='butt',zorder=1)
    for vid,color,label in zip(ids,('#007C91','#B26733'),('左转 ICV 实际路径','对向直行 ICV 实际路径')):
        rr=tr['controlled'][vid]
        ax.plot([r['x']-cx for r in rr],[r['y']-cy for r in rr],color=color,lw=2.3,label=label,zorder=3)
    ax.scatter(0,0,c='#222',marker='s',s=28,label='路口82参考点')
    ax.set(xlim=(-165,165),ylim=(-125,125),xlabel='相对路口参考点 x / m',ylabel='相对路口参考点 y / m',title='实际路网中的左转—对向直行交互')
    ax.set_aspect('equal');ax.legend(fontsize=9,loc='upper left',frameon=True);ax.grid(alpha=.15)
    fig.supxlabel('控制区按各进口行驶路径距停止线 150 m 定义；图中彩色线为原版实测车辆轨迹。',fontsize=9)
    save(fig,out,'fig98_network')

    fig,ax=plt.subplots(figsize=(11,3.6));ax.set_xlim(0,11);ax.set_ylim(0,3.6);ax.axis('off')
    boxes=[(.1,'路侧观测与 EFSS\n车辆、冲突点占用\n最早可行安全时隙'),(2.35,'RSSM 后验\n当前观测 + 历史隐态\n上一拍 Actor 动作'),(4.6,'冻结联合 Actor\n服务、优先级\n时隙与速度残差'),(6.85,'事务式时空调度\n偏序与时间窗校核\n整体提交或回退'),(9.1,'轨迹执行与屏障\n目标到达时刻 / 速度\n实时跟驰、TTC 校核')]
    for x0,label in boxes:
        ax.add_patch(FancyBboxPatch((x0,1.25),1.8,1.3,boxstyle='round,pad=.08',facecolor='#e9f2f4',edgecolor='#347d8c'))
        ax.text(x0+.9,1.9,label,ha='center',va='center',fontsize=10)
        if x0<9:ax.annotate('',xy=(x0+2.2,1.9),xytext=(x0+1.9,1.9),arrowprops={'arrowstyle':'->','color':'#333'})
    ax.plot([10,10,1],[1.15,.7,.7],color='#555',lw=1)
    ax.annotate('',xy=(1,1.15),xytext=(1,.7),arrowprops={'arrowstyle':'->','color':'#555'})
    ax.text(5.5,.3,'真实执行状态反馈 → 更新占用、预约及车辆请求 → 下一控制拍',ha='center',fontsize=10)
    ax.text(5.5,3.1,'冻结模型闭环评价：RSSM + Actor + EFSS / 时空事务图',ha='center',fontsize=13)
    save(fig,out,'fig99_architecture')
    print(json.dumps({k:e[k] for k in ['vehicle_ids','minimum_zone_speeds_mps','geometry_pet_seconds','eligible_count']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metrics',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();make_figures(a.metrics,a.output)
