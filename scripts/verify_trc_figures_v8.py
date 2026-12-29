"""Recompute empirical payloads, inspect vector PDFs, and sync only verified figures."""
from pathlib import Path
import argparse,bisect,csv,gzip,json,math,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import build_trc_figures_v8 as b


def verify(sync=False,review_incomplete_suite=False):
    from scripts.stage11_resources import protect_worker,wait_for_memory
    protect_worker();wait_for_memory()
    import pymupdf as fitz
    from PIL import Image
    from shapely.geometry import Polygon
    from scripts.stage12_figure_geometry import network,VIEW
    manifest=json.loads((b.QA/'manifest.json').read_text())
    required=list(range(1,14))
    if review_incomplete_suite:
        assert not sync,'An incomplete suite cannot be synchronized'
        assert manifest['figures']==[n for n in required if n!=6]
    else:assert manifest['figures']==required
    assert b.sha(b.__file__)==manifest['builder_sha256']
    for name,digest in manifest['inputs_sha256'].items():assert b.sha(ROOT/name)==digest,name
    b.load();b.NO_EXPORT=True
    if review_incomplete_suite:
        assert b.DATA['regime']['Q_crit'] is None
        assert not b.DATA['domain_plan']['canonical_all_p_tiers']
    for n in manifest['figures']:getattr(b,f'fig{n}')()
    assert set(b.AUDIT)=={b.NAMES[n-1] for n in manifest['figures']}
    assert b.clean(b.PAYLOAD)==manifest['numeric_payload'],'Numeric payload changed'
    assert b.clean(b.AUDIT)==manifest['layout_checks'],'Layout changed'
    for name,row in b.AUDIT.items():
        assert not row['errors'],(name,row['errors'])
        assert not row['text_collisions'],(name,row['text_collisions'])
        assert 8.8<=row['figsize'][0]<=9.4 and row['minimum_font_pt']>=10.5
    # Independent master-record aggregation for both quantitative comparison figures.
    data=json.loads((b.E/'trc_stage12_master_results.json').read_text());checks=0
    cells={(r['flow'],r['penetration']):r for r in data['regime']['cells']}
    for i,q in enumerate(b.FLOWS):
        for j,p in enumerate(b.PENS):
            means=cells[q,p]['means'];expected=min(means[m]['waiting_time'] for m in ('Signal-Control','Max-Pressure'))-means['CWM-DAG']['waiting_time']
            assert manifest['numeric_payload']['fig5']['gain'][i][j]==expected;checks+=1
    if not review_incomplete_suite:assert manifest['numeric_payload']['fig6/tiers']
    for q in manifest['numeric_payload'].get('fig6/tiers',[]):
        assert q<=data['regime']['Q_crit']
        for key in ('waiting_time','time_loss'):
            for method in b.SOTA:
                for p,observed in zip(b.PENS,manifest['numeric_payload'][f'fig6/{q}/{key}/{method}']):
                    rows=[r for r in data['scenarios'][method] if r['case'][:2]==[q,p]]
                    assert len(rows)==2
                    expected=sum(r['groups']['All'][key+'_sum'] for r in rows)/sum(r['groups']['All']['n'] for r in rows)
                    assert observed==expected;checks+=1
    payload=manifest['numeric_payload']
    for key in ('p_W_star','p_joint_star'):
        expected=[b.PENS.index(data['regime'][key][str(q)])-.5
                  if data['regime'][key][str(q)] in b.PENS else 5.5 for q in b.FLOWS]
        assert payload['fig5']['boundaries'][key]==expected;checks+=len(expected)
    assert payload['fig5']['Q_crit']==data['regime']['Q_crit'];checks+=1
    for key in ('waiting_time','time_loss'):
        for method,values in payload['fig5']['scaling'][key].items():
            assert values==[cells[q,1.]['means'][method][key] for q in b.FLOWS];checks+=len(values)
    assert payload['fig1/Qcrit']==data['regime']['Q_crit'];checks+=1
    assert payload['fig2/nominal_coverage']==data['protocol']['nominal_coverage'];checks+=2
    assert payload['fig3/burst_defaults']==data['protocol']['compatible_burst_defaults'];checks+=3
    assert payload['fig4/candidates']==sum(len(r['valid'])-1 for r in data['operator_search']);checks+=1
    def pooled(method,key,group='All',cases=None):
        rows=[r for r in data['scenarios'][method] if cases is None or tuple(r['case']) in cases]
        return sum(r['groups'][group][key+'_sum'] for r in rows)/sum(r['groups'][group]['n'] for r in rows)
    for method,(loss,count) in payload['fig7/pareto'].items():
        assert loss==pooled(method,'time_loss')
        assert count==sum(r['critical_conflicts'] for r in data['scenarios'][method]);checks+=2
    for key in ('icv_collisions','emergency_braking'):
        assert payload['fig7/'+key]==[sum(r[key] for r in data['scenarios'][m]) for m in b.SOTA];checks+=len(b.SOTA)
    peak={tuple(c) for c in payload['fig7/subset']}
    high={tuple(c) for c in data['domain_plan']['evaluation_high_demand']}
    if not high:high={tuple(c) for c in data['benchmark_cases']}
    assert peak=={c for c in high if c[0]==max(row[0] for row in high)};checks+=1
    for key in ('waiting_time','time_loss','rolling'):
        expected=[]
        for method in ('Max-Pressure','PPO','CWM-DAG'):
            rows=[r for r in data['scenarios'][method] if tuple(r['case']) in peak]
            expected.append(100*sum(r['rolling_count'] for r in rows)/sum(r['rolling_denominator'] for r in rows)
                            if key=='rolling' else pooled(method,key,cases=peak))
        assert payload['fig7/'+key]==expected;checks+=3
    for method in ('PPO','MAPPO','SAC'):
        assert payload['fig10/training/'+method]==data['training'][method];checks+=24
    for key,row in payload['fig10/coverage'].items():
        reference=data['conformal_audit']['pooled_vehicle_coverage'][key]['Overall']
        high=[100*r['empirical_coverage'] for q,r in data['conformal_audit']['pooled_vehicle_coverage'][key].items()
              if q!='Overall' and int(q)>=2000 and r['empirical_coverage'] is not None]
        assert row==dict(observed=100*reference['empirical_coverage'],nominal=100*reference['nominal_lower_bound_coverage'],
            high_demand_range=[min(high),max(high)]);checks+=4
    candidates=[];eligibility=[];best=[];incumbent=None
    for search in data['operator_search']:
        reference=search['per_demand']['analytical']
        for i in range(6):
            row=search['per_demand'].get(str(i));valid=bool(row and search['valid'][str(i)])
            value=sum(r['time_loss'] for r in row.values())/len(row) if valid else None
            accepted=valid and all(row[q][k]<=reference[q][k]+1e-10 for q in reference for k in ('waiting_time','time_loss'))
            accepted=accepted and sum(reference[q]['time_loss']-row[q]['time_loss'] for q in reference)/len(reference)>1e-8
            if accepted:incumbent=value if incumbent is None else min(incumbent,value)
            candidates.append(value);eligibility.append(accepted);best.append(incumbent)
    assert payload['fig10/search']==candidates and payload['fig10/search_eligible']==eligibility and payload['fig10/best_eligible']==best
    assert payload['fig10/analytical']==sum(r['time_loss'] for r in data['operator_search'][0]['per_demand']['analytical'].values())/6
    checks+=3*len(candidates)+1
    methods=('NonCoop-Rule','Signal-Control','Max-Pressure','PPO','CWM-DAG')
    assert payload['fig11/hdv']==[pooled(m,'time_loss','HDV') for m in methods];checks+=5
    for key in ('critical_ttc','critical_pet','critical_drac'):
        assert payload['fig11/'+key]==[sum(r[key] for r in data['scenarios'][m]) for m in methods];checks+=5
    for method in methods:
        values=sorted(v for r in data['scenarios'][method] for v in r['groups']['ICV']['time_loss_values'])
        assert payload['fig11/cdf/'+method]==values;checks+=len(values)
    for key in ('waiting_time','time_loss','icv_collisions'):
        expected=[sum(r[key] for r in data['scenarios'][m]) if key=='icv_collisions' else pooled(m,key) for m in b.ABLATIONS]
        assert payload['fig12/'+key]==expected;checks+=len(expected)
    for key in ('p50_ms','p99_ms'):
        for method,rows in data['latency']['results'].items():
            if method in ('NonCoop-Rule','Signal-Control'):continue
            expected=[rows[str(q)][key] for q in sorted(map(int,rows))]
            assert payload[f'fig13/{key}/{method}']==expected;checks+=len(expected)
    assert all(case[1]==payload['fig13/protocol']['penetration'] for case in data['latency']['case_plan'])
    assert payload['fig13/protocol']['warmup_seconds']==data['latency']['warmup_seconds'];checks+=2
    showcase=manifest['numeric_payload']['fig8'];assert showcase['view']==list(VIEW)
    for vehicle in showcase['vehicle_proofs']:
        assert network()['pavement'].buffer(.6).covers(Polygon(vehicle['rectangle']))
        assert abs(vehicle['length']-5.)<1e-12 and abs(vehicle['width']-1.8)<1e-12
    for count in showcase['callouts']:
        row=next(r for r in showcase['telemetry'][count['method']] if r['time']==count['time'])
        assert all(row[key]==count[key] for key in ('moving','stopped','total'))
        drawn=[v for v in showcase['vehicle_proofs'] if v['method']==count['method'] and v['t']==count['time']]
        assert len(drawn)==count['total'];checks+=3
    # Independently recount raw rows with literal crop bounds and the declared stop threshold.
    center=network()['center'];case=tuple(showcase['case']);times=set(showcase['times'])
    for method in showcase['methods']:
        path=b.folder(case,method)/'vehicle_trajectory.csv';source=path if path.exists() else Path(str(path)+'.gz')
        opener=gzip.open if source.suffix=='.gz' else open
        independent={t:{'moving':0,'stopped':0,'ids':set()} for t in times}
        proofs=[v for v in showcase['vehicle_proofs'] if v['method']==method]
        tracks={v['vehicle_id']:[] for v in proofs}
        with opener(source,'rt') as f:
            for row in csv.DictReader(f):
                t=round(float(row['simulation_time']),1)
                x,y=float(row['x'])-center[0],float(row['y'])-center[1]
                if row['vehicle_id'] in tracks and 55<=t<=665 and -48<=x<=48 and -42<=y<=42:
                    tracks[row['vehicle_id']].append(row)
                if t not in times:continue
                if -36<=x<=36 and -30<=y<=30:
                    assert row['vehicle_id'] not in independent[t]['ids']
                    independent[t]['ids'].add(row['vehicle_id'])
                    independent[t]['stopped' if float(row['speed'])<.1 else 'moving']+=1
        for t,row in independent.items():
            count=next(r for r in showcase['callouts'] if r['method']==method and r['time']==t)
            assert all(count[k]==row[k] for k in ('moving','stopped'))
            drawn={v['vehicle_id'] for v in showcase['vehicle_proofs'] if v['method']==method and v['t']==t}
            assert drawn==row['ids'];checks+=3
        # Independently derive each heading from the raw neighboring positions,
        # or from the actual lane's scaled polyline distance when stopped.
        for proof in proofs:
            track=tracks[proof['vehicle_id']];ts=[float(r['simulation_time']) for r in track]
            i=bisect.bisect_left(ts,proof['t']);row=track[i];assert ts[i]==proof['t']
            direction=None;heading_source='lane_tangent'
            if float(row['speed'])>=.1 and 0<i<len(track)-1:
                dx=float(track[i+1]['x'])-float(track[i-1]['x'])
                dy=float(track[i+1]['y'])-float(track[i-1]['y'])
                if math.hypot(dx,dy)>1e-6:
                    direction=(dx,dy);heading_source='consecutive_positions'
            if direction is None:
                lane=network()['lanes'][row['lane_id']];points=lane['points'];cumulative=[0.]
                for a,z in zip(points[:-1],points[1:]):
                    cumulative.append(cumulative[-1]+math.hypot(z[0]-a[0],z[1]-a[1]))
                distance=min(cumulative[-1],max(0.,float(row['lane_position'])*cumulative[-1]/lane['length']))
                j=min(len(cumulative)-2,max(0,bisect.bisect_right(cumulative,distance)-1))
                direction=points[j+1]-points[j]
            angle=math.atan2(direction[1],direction[0]);delta=angle-proof['heading_radians']
            assert abs(math.atan2(math.sin(delta),math.cos(delta)))<1e-8
            assert proof['heading_source']==heading_source and proof['lane_id']==row['lane_id']
            front=b.np.array([float(row['x'])-center[0],float(row['y'])-center[1]])
            unit=b.np.array([math.cos(angle),math.sin(angle)]);normal=b.np.array([-unit[1],unit[0]])
            body_center=front-unit*proof['length']/2
            corners=[body_center+a*unit*proof['length']/2+z*normal*proof['width']/2
                     for a,z in ((1,1),(-1,1),(-1,-1),(1,-1),(1,1))]
            assert b.np.allclose(proof['front'],front,atol=1e-8,rtol=0)
            assert b.np.allclose(proof['center'],body_center,atol=1e-8,rtol=0)
            assert b.np.allclose(proof['rectangle'],corners,atol=1e-8,rtol=0)
            checks+=6
    assert all(not r['ttc_alert'] and not r['active_ssm_alert_encounters'] and r['stopped']<=1 for r in showcase['telemetry']['CWM-DAG'])
    # Reconstruct space-time ordinates directly from archived rows, independently
    # of the plotting helper, including the reverse movement's conflict point.
    from scripts.stage10_metrics import geometry
    geom=geometry();spacetime=payload['fig9'];u,v,a,c,index=spacetime['pair']
    import xml.etree.ElementTree as ET
    from scripts.stage12_benchmark import demand
    departures={v.get('id'):float(v.get('depart')) for v in ET.parse(demand(tuple(spacetime['case']))/'demand/traffic.rou.xml').getroot().findall('vehicle')}
    assert spacetime['minimum_departure_time']==300. and spacetime['maximum_departure_gap_s']==3.
    assert spacetime['departure_times']=={vid:departures[vid] for vid in (u,v)}
    assert min(departures[u],departures[v])>=300. and abs(departures[u]-departures[v])<=3.;checks+=4
    native_times={vid:next(t for t,s in zip(spacetime['curves']['NonCoop-Rule'][vid]['time'],spacetime['curves']['NonCoop-Rule'][vid]['progress'])
        if s>=spacetime['curves']['NonCoop-Rule'][vid]['zone'][0]) for vid in (u,v)}
    assert native_times==spacetime['native_entry_times'];checks+=2
    for method,curves in spacetime['curves'].items():
        summary=b.folder(tuple(spacetime['case']),method)/'vehicle_summary.csv'
        with summary.open() as stream:outcomes={row['vehicle_id']:row for row in csv.DictReader(stream)}
        for vid in (u,v):
            assert outcomes[vid]['completed']=='True' and outcomes[vid]['teleport']!='True' and outcomes[vid]['collision']!='True'
            checks+=3
        path=b.folder(tuple(spacetime['case']),method)/'vehicle_trajectory.csv'
        source=path if path.exists() else Path(str(path)+'.gz')
        opener=gzip.open if source.suffix=='.gz' else open
        records={u:[],v:[]}
        with opener(source,'rt') as stream:
            for row in csv.DictReader(stream):
                if row['vehicle_id'] not in records:continue
                t=round(float(row['simulation_time']),1)
                x,y=float(row['x'])-center[0],float(row['y'])-center[1]
                if 55<=t<=665 and -48<=x<=48 and -42<=y<=42:
                    records[row['vehicle_id']].append(row)
        for vid,lane,other in ((u,a,c),(v,c,a)):
            connection=geom.connections[lane]
            point,_,_,half,_=geom.conflicts[(lane,other)][index]
            expected={'time':[],'progress':[],'speed':[],'zone':[-half,half+5.]}
            for row in records[vid]:
                lid=row['lane_id'];position=float(row['lane_position'])
                if lid in connection.internal:
                    distance=connection.offsets[connection.internal.index(lid)]+position
                elif row['edge_id']==connection.outgoing_edge:distance=connection.path_length+position
                elif row['distance_to_stop_line']:distance=-float(row['distance_to_stop_line'])
                else:continue
                expected['time'].append(float(row['simulation_time']))
                expected['progress'].append(distance-point)
                expected['speed'].append(float(row['speed']))
            assert curves[vid]==expected,(method,vid,'Space-time payload mismatch')
            checks+=3*len(expected['time'])+2
    output={};render=b.QA/'pdf_render';render.mkdir(exist_ok=True)
    names=[b.NAMES[n-1] for n in manifest['figures']]
    for name in names:
        pdf=b.OUT/(name+'.pdf');png=b.OUT/(name+'.png')
        assert b.sha(pdf)==manifest['outputs'][pdf.name] and b.sha(png)==manifest['outputs'][png.name]
        doc=fitz.open(pdf);assert len(doc)==1;page=doc[0]
        assert 8.8<=page.rect.width/72<=9.4
        fonts=page.get_fonts(full=True);assert fonts
        for font in fonts:
            assert 'TimesNewRoman' in font[3].replace('-',''),font
            assert doc.extract_font(font[0])[3]
        spans=[s for block in page.get_text('dict')['blocks'] if block['type']==0 for line in block['lines'] for s in line['spans']]
        assert spans and all(s['color']==0 for s in spans)
        assert all(s['size']>=10.49 for s in spans)
        assert not any(word in page.get_text().lower() for word in ('h-cpdag','gpu','cuda','vmap'))
        assert not page.get_images(),'Raster content found in vector PDF'
        with Image.open(png) as im:
            assert all(abs(d-300)<.01 for d in im.info['dpi'])
            assert abs(im.width-page.rect.width/72*300)<=1 and abs(im.height-page.rect.height/72*300)<=1
        page.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False).save(render/(name+'.png'))
        output[name]=dict(pdf_sha256=b.sha(pdf),png_sha256=b.sha(png),fonts=[f[3] for f in fonts],all_text_black=True,native_vector=True)
        doc.close()
    if sync:
        # Visual review is recorded only after inspecting the actual rendered pages.
        visual=json.loads((b.QA/'visual_review.json').read_text())
        assert visual['passed'] and visual['manifest_sha256']==b.sha(b.QA/'manifest.json')
        assert set(visual['reviewed_figures'])==set(b.NAMES)
        for destination in (ROOT/'paper_trc/figures',b.BRAIN):
            destination.mkdir(parents=True,exist_ok=True)
            for name in b.NAMES:
                for extension in ('pdf','png'):
                    source=b.OUT/(name+'.'+extension);target=destination/source.name
                    if target.exists() and b.sha(target)!=b.sha(source):
                        archive=b.QA/'pre_sync_archive'/('paper' if destination==ROOT/'paper_trc/figures' else 'author')
                        archive.mkdir(parents=True,exist_ok=True)
                        old=archive/(target.stem+'_'+b.sha(target)[:12]+target.suffix)
                        if not old.exists():shutil.copyfile(target,old)
                        assert b.sha(old)==b.sha(target)
                    shutil.copyfile(source,target);assert b.sha(target)==b.sha(source)
    report=dict(passed=True,figures=len(names),requested_suite_complete=not review_incomplete_suite,
        manifest_sha256=b.sha(b.QA/'manifest.json'),
        master_sha256=b.sha(b.E/'trc_stage12_master_results.json'),verifier_sha256=b.sha(__file__),
        missing_figures=[6] if review_incomplete_suite else [],
        scope='Technical review of available figures only; Fig. 6 lacks an established all-penetration domain.' if review_incomplete_suite else 'Complete requested suite.',
        numeric_checks=checks,numeric_payload_recomputed=True,
        geometry_verified=True,callout_telemetry_equal=True,layout_recomputed=True,synced=sync,outputs=output)
    filename='partial_verification.json' if review_incomplete_suite else 'verification.json'
    (b.QA/filename).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,figures=len(names),requested_suite_complete=not review_incomplete_suite,numeric_checks=checks,synced=sync)))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--sync',action='store_true')
    parser.add_argument('--review-incomplete-suite',action='store_true',
        help='Review the other 12 figures when no all-penetration domain exists; never permits sync or full-suite acceptance.')
    args=parser.parse_args()
    if args.sync and args.review_incomplete_suite:parser.error('Incomplete-suite review never permits synchronization')
    verify(args.sync,args.review_incomplete_suite)
