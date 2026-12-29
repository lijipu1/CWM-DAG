"""Observed trajectories, shared spatial telemetry and transparent window selection."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import csv,gzip,math
import xml.etree.ElementTree as ET
import numpy as np
from scripts.stage12_figure_geometry import network,VIEW,in_view,telemetry,heading,draw_road,draw_vehicle,footprint,dimensions
from scripts.stage11_showcase_telemetry import projected_ttc


def direct_labels(ax,points):
    from shapely.geometry import box,Point
    ax.margins(x=.32,y=.3);fig=ax.figure;fig.set_dpi(300);fig.canvas.draw()
    renderer=fig.canvas.get_renderer();placed=[]
    markers=[Point(ax.transData.transform((x,y))).buffer(20) for x,y,_ in points]
    for x,y,label in points:
        accepted=False
        for radius in (12,20,30,42,56,72):
            for dx,dy in ((radius,0),(-radius,0),(0,radius),(0,-radius),(radius,radius),(-radius,radius),(radius,-radius),(-radius,-radius)):
                annotation=ax.annotate(label,(x,y),xytext=(dx,dy),textcoords='offset points',
                    ha='left' if dx>0 else 'right' if dx<0 else 'center',va='center',fontsize=11,color='black')
                fig.canvas.draw();bounds=box(*annotation.get_window_extent(renderer).extents)
                inside=box(*ax.get_window_extent(renderer).extents).buffer(-8).covers(bounds)
                if inside and all(bounds.distance(other)>=6 for other in placed+markers):
                    placed.append(bounds);accepted=True;break
                annotation.remove()
            if accepted:break
        if not accepted:raise ValueError('No clear direct-label placement for '+label)


def trajectory(builder,case,method):
    path=builder.folder(case,method)/'vehicle_trajectory.csv'
    source=path if path.exists() else Path(str(path)+'.gz')
    builder.INPUTS[str(source.relative_to(builder.ROOT))]=builder.sha(source)
    opener=gzip.open if source.suffix=='.gz' else open
    center=network()['center'];frames=defaultdict(list);tracks=defaultdict(list)
    with opener(source,'rt') as f:
        for r in csv.DictReader(f):
            t=round(float(r['simulation_time']),1)
            if not 55<=t<=665:continue
            x,y=float(r['x'])-center[0],float(r['y'])-center[1]
            if not (VIEW[0]-12<=x<=VIEW[2]+12 and VIEW[1]-12<=y<=VIEW[3]+12):continue
            frames[t].append(r);tracks[r['vehicle_id']].append(r)
    ssm=builder.folder(case,method)/'ssm.xml';builder.INPUTS[str(ssm.relative_to(builder.ROOT))]=builder.sha(ssm)
    alerts=[]
    for conflict in ET.parse(ssm).getroot().iter('conflict'):
        minimum=conflict.find('minTTC')
        if minimum is None:continue
        try:value=float(minimum.get('value'))
        except (ValueError,TypeError):continue
        if 0<=value<1.5:
            alerts.append(dict(begin=float(conflict.get('begin')),end=float(conflict.get('end')),
                ego=conflict.get('ego'),foe=conflict.get('foe'),minimum_ttc=value,minimum_time=float(minimum.get('time'))))
    summary=builder.folder(case,method)/'vehicle_summary.csv'
    builder.INPUTS[str(summary.relative_to(builder.ROOT))]=builder.sha(summary)
    with summary.open() as stream:outcomes={r['vehicle_id']:r for r in csv.DictReader(stream)}
    return dict(frames=frames,tracks=tracks,ssm_alert_encounters=alerts,vehicle_outcomes=outcomes)


def sample(data,t,include_ttc=False):
    net=network();frame=data['frames'].get(round(t,1),[]);visible=[r for r in frame if in_view(r,net['center'])]
    result=dict(time=t,**telemetry(frame,net['center']))
    result['mean_speed']=sum(float(r['speed']) for r in visible)/len(visible) if visible else None
    if include_ttc:
        vehicles=[]
        for r in visible:
            direction,_=heading(r,data['tracks'][r['vehicle_id']],net)
            vehicles.append(dict(veh_id=r['vehicle_id'],x=float(r['x']),y=float(r['y']),
                angle=math.degrees(math.atan2(direction[0],direction[1])),length=5.,width=1.8,speed=float(r['speed'])))
        ttc,pair=projected_ttc(vehicles)
        result.update(projected_body_ttc=ttc,ttc_pair=pair,ttc_alert=ttc is not None and ttc<1.5)
        ids={r['vehicle_id'] for r in visible}
        result['active_ssm_alert_encounters']=sum(a['begin']<=t<=a['end'] and {a['ego'],a['foe']}<=ids for a in data['ssm_alert_encounters'])
    return result


@lru_cache(maxsize=1)
def select_window(builder):
    candidates=[]
    own={tuple(r['case']):r for r in builder.records('CWM-DAG')}
    for other in ('PPO','FCFS-AIM'):
        compare={tuple(r['case']):r for r in builder.records(other)}
        pressure={tuple(r['case']):r for r in builder.records('Max-Pressure')}
        for case,r in own.items():
            if case[0]<2000 or case[1]<.8 or r['completion_pct']<100 or r['icv_collisions']:continue
            if case not in compare or case not in pressure:continue
            gain=min(compare[case]['groups']['All']['waiting_time'],pressure[case]['groups']['All']['waiting_time'])-r['groups']['All']['waiting_time']
            if gain>0:candidates.append((gain,case,other))
    net=network();failures=[]
    ranked=[]
    for preferred in ('PPO','FCFS-AIM'):
        ranked.extend(sorted((r for r in candidates if r[2]==preferred),reverse=True)[:12])
    for gain,case,other in ranked:
        from scripts.stage12_benchmark import demand
        route=demand(case)/'demand/traffic.rou.xml';sizes=dimensions(route)
        builder.INPUTS[str(route.relative_to(builder.ROOT))]=builder.sha(route)
        assert builder.sha(route)==own[case]['route_sha256']
        assert set(sizes.values())=={(5.,1.8)},'Update all physical diagnostics if vehicle dimensions change'
        methods=('Max-Pressure',other,'CWM-DAG');data={m:trajectory(builder,case,m) for m in methods}
        counts={m:{t:sample(d,t) for t in d['frames']} for m,d in data.items()}
        windows=[]
        for start in range(80,650):
            times=[float(start+d) for d in (0,2,4,6)]
            if any(t not in counts[m] for m in methods for t in times):continue
            ours=[counts['CWM-DAG'][t] for t in times]
            if any(r['stopped']>1 or r['moving']<2 or (r['mean_speed'] or 0)<6 for r in ours):continue
            base_counts=[sum(counts[m][t]['stopped'] for t in times) for m in methods[:-1]]
            own_stopped=sum(r['stopped'] for r in ours)
            if any(total<4 or total<=own_stopped for total in base_counts):continue
            score=sum(base_counts)-own_stopped
            windows.append((score,times))
        for score,times in sorted(windows,reverse=True)[:60]:
            series_times=[round(v,1) for v in np.arange(times[0],times[-1]+.01,.2)]
            own_series=[sample(data['CWM-DAG'],t,True) for t in series_times]
            if any(r['ttc_alert'] or r['active_ssm_alert_encounters'] or r['stopped']>1 for r in own_series):continue
            valid=True
            for m in methods:
                for t in times:
                    for r in data[m]['frames'][t]:
                        if not in_view(r,net['center']):continue
                        direction,_=heading(r,data[m]['tracks'][r['vehicle_id']],net)
                        rectangle,_=footprint(np.array([float(r['x']),float(r['y'])])-net['center'],direction,*sizes[r['vehicle_type']])
                        if not net['pavement'].buffer(.6).covers(rectangle):valid=False
            if valid:return dict(case=case,methods=methods,times=times,series_times=series_times,data=data,dimensions=sizes,
                selection=dict(waiting_gain_s=gain,stopped_count_contrast=score,ranked_candidates=len(candidates),
                    baseline_preference='PPO is tested first as the requested learning paradigm; FCFS-AIM is a fallback only if no tested PPO window satisfies all constraints. Each displayed baseline must have at least four stopped-vehicle frame counts and strictly exceed the CWM-DAG stopped total.',
                    criterion='Positive scenario waiting advantage over both displayed baselines, demand at least 2000, penetration at least 80%; at most twelve scenarios per baseline are tested in descending paired waiting advantage, then windows in descending stopped-count contrast, with at most one stopped CWM-DAG vehicle and no projected-body TTC below 1.5 s throughout the six-second window.',
                    scope='Deliberately selected illustrative advantage window, not an unbiased estimate of average performance.',failed_cases=failures))
        failures.append(dict(case=case,comparison=other,reason='No window met every geometric, speed, queue and projected-TTC requirement'))
    raise ValueError('No observed showcase window meets all requested constraints; no trajectory is altered')


def render_showcase(b):
    selection=select_window(b);case=selection['case'];methods=selection['methods'];times=selection['times'];net=network()
    fig=b.plt.figure(figsize=(9.2,8.8));proof=[];series={};callouts=[]
    for j,t in enumerate(times):fig.text(.164+j*.228,.947,f't{j+1} = {t:.1f} s',ha='center',fontsize=12.5,fontweight='bold')
    for i,m in enumerate(methods):
        fig.text(.055,.91-i*.205,f'({chr(97+i)}) {m}'+(' (Ours)' if m=='CWM-DAG' else ''),fontsize=12.5,fontweight='bold')
        data=selection['data'][m]
        series[m]=[sample(data,t,True) for t in selection['series_times']]
        for j,t in enumerate(times):
            ax=fig.add_axes([.055+j*.228,.732-i*.205,.218,.17]);draw_road(ax,net)
            selected=[]
            for r in data['frames'][t]:
                if in_view(r,net['center']):
                    item=draw_vehicle(ax,r,data['tracks'][r['vehicle_id']],selection['dimensions'][r['vehicle_type']],net);item.update(method=m);proof.append(item);selected.append(r)
            count=telemetry(data['frames'][t],net['center']);assert len(selected)==count['total']
            same=next(r for r in series[m] if abs(r['time']-t)<.01)
            assert all(count[k]==same[k] for k in ('moving','stopped','total'))
            text=ax.text(-34,28,f'M: {count["moving"]}\nS: {count["stopped"]}',ha='left',va='top',fontsize=11,
                color='black',bbox=dict(boxstyle='round,pad=.15',fc='#EAF0E7',ec='none'),zorder=30)
            ax._grass_callouts=[text];callouts.append(dict(method=m,time=t,**count))
    for j,(key,label) in enumerate([('moving','Moving\n(veh)'),('stopped','Stopped\n(veh)'),('mean_speed','Speed\n(m/s)')]):
        ax=fig.add_axes([.11,.062+j*.075,.85,.055]);b.style(ax)
        for m in methods:
            ax.plot(selection['series_times'],[r[key] for r in series[m]],color=b.C[m],lw=1.4)
        for t in times:ax.axvline(t,color='#94A3B8',ls='--',lw=.6)
        ax.set(xlim=(times[0]-.2,times[-1]+.2),xticks=times)
        ax.set_ylabel(label,rotation=0,ha='right',va='center',labelpad=12)
        from matplotlib.ticker import MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2,integer=key!='mean_speed'))
        if j==0:ax.set_xlabel('Simulation time (s)')
        else:ax.set_xticklabels([])
    b.legend(fig,methods,ncol=3,y=.312)
    fig.text(.055,.985,f'Junction 82: {case[0]} veh/h, p = {100*case[1]:.0f}%, seed {case[2]}    M: moving; S: stopped    Crimson: ICV; slate: HDV',fontsize=11,va='top')
    from shapely.geometry import box
    fig.set_dpi(300);fig.canvas.draw();grass=box(*VIEW).difference(net['pavement'])
    grass_checks=[]
    for ax in fig.axes:
        for text in getattr(ax,'_grass_callouts',[]):
            bb=text.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
            xy=ax.transData.inverted().transform([[bb.x0,bb.y0],[bb.x1,bb.y1]])
            passed=grass.covers(box(*xy.ravel()));grass_checks.append(passed)
    assert len(grass_checks)==12 and all(grass_checks),'A map callout covers the pavement'
    b.PAYLOAD['fig8']=dict(case=case,methods=methods,times=times,view=VIEW,stop_speed=.1,selection=selection['selection'],
        spatial_count_definition='Inclusive crop applied to the recorded SUMO front-bumper position, identically for drawn vehicle membership, callouts and every telemetry sample.',
        telemetry=series,callouts=callouts,vehicle_proofs=proof,callouts_on_grass=grass_checks,vehicle_dimensions=selection['dimensions'],
        ttc_definition='Straight constant-velocity oriented-body projection over 10 s; null means no projected contact. This is not the SUMO SSM safety estimator.',
        additional_ssm_check='Zero active recorded SSM encounters with minimum TTC below 1.5 s and both vehicles inside the exact crop throughout the selected CWM-DAG window. Encounter minima are conservatively applied over the entire recorded encounter interval; they are not imputed as instantaneous TTC values.')
    b.save(fig,8)


def render_spacetime(b):
    selection=select_window(b);case=selection['case'];methods=('NonCoop-Rule','Max-Pressure',selection['methods'][1],'CWM-DAG')
    from scripts.stage12_benchmark import case_name,demand
    from scripts.stage10_metrics import geometry
    geom=geometry();ledger=b.read(b.E/'opportunities'/f'{case_name(case)}.json')
    route=demand(case)/'demand/traffic.rou.xml';b.INPUTS[str(route.relative_to(b.ROOT))]=b.sha(route)
    departures={v.get('id'):float(v.get('depart')) for v in ET.parse(route).getroot().findall('vehicle')}
    data={m:selection['data'].get(m) or trajectory(b,case,m) for m in methods}
    def progress(rows,lane,other,index):
        conn=geom.connections[lane];point,_,_,half,_=geom.conflicts[(lane,other)][index];values=[]
        if not any(r['lane_id'] in conn.internal for r in rows):return [],[-half,half+5.]
        for r in rows:
            lid=r['lane_id'];position=float(r['lane_position'])
            if lid in conn.internal:s=conn.offsets[conn.internal.index(lid)]+position
            elif r['edge_id']==conn.outgoing_edge:s=conn.path_length+position
            elif r['distance_to_stop_line']:s=-float(r['distance_to_stop_line'])
            else:continue
            values.append((float(r['simulation_time']),s-point,float(r['speed'])))
        return values,[-half,half+5.]
    selected=None
    for ordinal,(u,v,a,c,index) in enumerate(ledger['opportunities']):
        if geom.conflicts[(a,c)][index][2]:continue
        if min(departures[u],departures[v])<300. or abs(departures[u]-departures[v])>3.:continue
        payload={};valid=True
        for m in methods:
            payload[m]={}
            for vid,lane,other in ((u,a,c),(v,c,a)):
                outcome=data[m]['vehicle_outcomes'].get(vid,{})
                if (outcome.get('completed')!='True' or outcome.get('teleport')=='True'
                        or outcome.get('collision')=='True'):
                    valid=False;break
                values,zone=progress(data[m]['tracks'].get(vid,[]),lane,other,index)
                if not values or min(row[1] for row in values)>zone[0] or max(row[1] for row in values)<zone[1]:valid=False;break
                payload[m][vid]=dict(time=[r[0] for r in values],progress=[r[1] for r in values],speed=[r[2] for r in values],zone=zone)
            if not valid:break
        if valid:
            native_entry={vid:next(t for t,s in zip(payload['NonCoop-Rule'][vid]['time'],payload['NonCoop-Rule'][vid]['progress'])
                if s>=payload['NonCoop-Rule'][vid]['zone'][0]) for vid in (u,v)}
            selected=(u,v,a,c,index);break
    assert selected is not None,'No common fully observed conflicting pair'
    window=[min(t for rs in payload.values() for r in rs.values() for t in r['time'])-1,
            max(t for rs in payload.values() for r in rs.values() for t in r['time'])+1]
    limits=[min(s for rs in payload.values() for r in rs.values() for s in r['progress'])-2,
            max(s for rs in payload.values() for r in rs.values() for s in r['progress'])+2]
    fig,axes=b.plt.subplots(2,2,figsize=(9.2,5.2));fig.subplots_adjust(left=.10,right=.985,bottom=.12,top=.86,wspace=.28,hspace=.52)
    for ax,m in zip(axes.flat,methods):
        for i,vid in enumerate(selected[:2]):
            r=payload[m][vid];ax.axhspan(*r['zone'],color=['#EAF3F0','#F7EDED'][i],alpha=.5,zorder=0)
            ax.plot(r['time'],r['progress'],color=['#0F766E','#B91C1C'][i],ls=['-','--'][i],lw=1.5)
        ax.set(xlim=window,ylim=limits,xlabel='Simulation time (s)',ylabel='Progress from\nconflict point (m)');b.style(ax);b.heading(ax,m)
    fig.legend(handles=[b.Line2D([],[],color='#0F766E',label='Vehicle 1'),b.Line2D([],[],color='#B91C1C',ls='--',label='Vehicle 2')],loc='upper right',bbox_to_anchor=(.985,.995),ncol=2,frameon=False)
    fig.text(.10,.965,f'{case[0]} veh/h, p = {100*case[1]:.0f}%, seed {case[2]}',fontsize=11)
    b.PAYLOAD['fig9']=dict(case=case,pair=selected,ordinal=ordinal,window=window,curves=payload,
        minimum_departure_time=300.,maximum_departure_gap_s=3.,departure_times={vid:departures[vid] for vid in selected[:2]},native_entry_times=native_entry,
        selection='First frozen non-merge opportunity with both generated departures at or after 300 s and at most 3 s apart, with both complete swept passages observed for all four methods; both vehicles finish without collision or teleport. The common late-demand arrival cohort uses frozen exogenous departure times, without filtering comparative delay or speed outcomes.')
    b.save(fig,9)
