"""Independent registered-episode verification against retained raw observations."""
from pathlib import Path
import sys, json, math, gzip, hashlib, argparse, collections, xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import OUT,EVIDENCE,SOURCE,sha,write,environment,memory_gate,case_name
from scripts.stage13_measurements import read_rows

def finite(value):
    if isinstance(value,float):assert math.isfinite(value)
    elif isinstance(value,dict):
        for v in value.values():finite(v)
    elif isinstance(value,list):
        for v in value:finite(v)

def uncompressed_sha(path):
    if path.exists():return sha(path)
    h=hashlib.sha256()
    with gzip.open(str(path)+'.gz','rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def near(a,b):assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-10),(a,b)

KINEMATICS_CACHE={}
def verify_kinematics(raw,metrics):
    """Independent column-wise recomputation from the retained step records."""
    import pandas as pd
    import numpy as np
    key=str(raw)
    if key not in KINEMATICS_CACHE:
        path=raw/'vehicle_trajectory.csv'
        if not path.exists():path=Path(str(path)+'.gz')
        frame=pd.read_csv(path,usecols=['vehicle_id','vehicle_type','simulation_time','acceleration',
            'inside_target_junction','distance_to_stop_line'])
        grouped=frame.groupby('vehicle_id',sort=False)
        dt=grouped.simulation_time.diff();previous_acceleration=grouped.acceleration.shift()
        adjacent=np.abs(dt-metrics['simulation_step_s'])<1e-6
        zone=frame.inside_target_junction|frame.distance_to_stop_line.between(0,150)
        previous_zone=zone.groupby(frame.vehicle_id,sort=False).shift(fill_value=False)
        jerk=((frame.acceleration-previous_acceleration).abs()/dt)[adjacent&zone&previous_zone]
        result={}
        for kind in ('All','ICV','HDV'):
            values=jerk if kind=='All' else jerk[frame.loc[jerk.index,'vehicle_type']==kind]
            result[kind]=dict(jerk_samples=len(values),jerk_sum=float(values.sum()),
                mean_abs_jerk_mps3=float(values.mean()) if len(values) else None)
        for name,mask in [('harsh',frame.acceleration < -3),('emergency',frame.acceleration <= -4.4)]:
            previous=mask.groupby(frame.vehicle_id,sort=False).shift(fill_value=False)
            result[name+'_events']=int((mask&~(adjacent&previous)).sum())
            result[name+'_samples']=int(mask.sum())
        KINEMATICS_CACHE[key]=result
    result=KINEMATICS_CACHE[key]
    for kind in ('All','ICV','HDV'):
        assert result[kind]['jerk_samples']==metrics[kind]['jerk_samples']
        near(result[kind]['jerk_sum'],metrics[kind]['jerk_sum'])
        if result[kind]['jerk_samples']:near(result[kind]['mean_abs_jerk_mps3'],metrics[kind]['mean_abs_jerk_mps3'])
    assert result['harsh_events']==metrics['harsh_brakes_lt_3_0']
    assert result['emergency_events']==metrics['emergency_brakes_le_4_4']
    assert result['harsh_samples']==metrics['harsh_braking_samples']
    assert result['emergency_samples']==metrics['emergency_braking_samples']

def verify_shield_fallback(source,metrics):
    path=source/'pair/controlled/runtime/plan_log.jsonl'
    with (path.open() if path.exists() else gzip.open(str(path)+'.gz','rt')) as stream:
        plans=[json.loads(line) for line in stream]
    key=lambda time,vehicle:(round(float(time),6),vehicle)
    managed={key(r['simulation_time'],r['vehicle_id']):r for r in plans}
    assert len(managed)==len(plans)
    guards=json.loads((source/'hdv_guard_events.json').read_text())
    assert len({key(r['time'],r['vehicle_id']) for r in guards})==len(guards)
    native=[]
    for row in guards:
        assert row['cap'] is not None
        identity=key(row['time'],row['vehicle_id'])
        if identity in managed:near(managed[identity]['in_junction_hdv_cap'],row['cap'])
        else:native.append(row)
    fallback=sum(bool(r.get('physical_guard_revoked_entry') or r.get('in_junction_hdv_cap') is not None) for r in plans)+len(native)
    denominator=len(plans)+len(native)
    near(metrics['shield_fallback_rate_pct'],100*fallback/max(1,denominator))
    return dict(fallback_control_rows=fallback,total_control_rows=denominator,
        managed_plan_rows=len(plans),additional_native_guard_rows=len(native),independently_recomputed=True)

def verify_episode(job,raw_hashes=True):
    d=OUT/job['group']/case_name(job['case'])/job['method']
    complete=json.loads((d/'complete.json').read_text());m=json.loads((d/'metrics.json').read_text());finite(m);finite(complete)
    assert sha(d/'metrics.json')==complete['metrics_sha256']
    assert m['case']==job['case'] and m['method']==job['method'] and m['group']==job['group']
    source=ROOT/complete['reused_from'] if complete.get('reused_from') else d
    raw=source/'pair/controlled';vs=read_rows(raw/'vehicle_summary.csv')
    if (job['group']=='ablation' or job['group'].startswith('dev_') or job.get('stress') or job.get('severity') or job.get('topology')) and job['method'] not in ('NonCoop-Rule','Signal-Control','Max-Pressure'):
        from scripts.stage13_protocol import config as module_config
        expected_config=module_config('V5' if job.get('topology') and job['method']=='V6' else job['method'],job.get('setting'))
        expected_config['reciprocal_explore_seed']=job['case'][2]
        actual_config=json.loads((source/'gap_config.json').read_text())
        assert actual_config==expected_config,'Recorded controller modules differ from the registered configuration'
    vehicles={v['vehicle_id']:v for v in vs};assert len(vs)==len(vehicles)
    route=source/'pair/demand/traffic.rou.xml';ids={v.get('id') for v in ET.parse(route).getroot().findall('vehicle')}
    assert ids==set(vehicles),'Generated vehicle denominator differs from route'
    assert sha(route)==m['route_sha256']==complete['route_sha256']
    assert len(ids)==m['generated_population']==m['All']['n']
    assert sum(v['completed']=='True' for v in vs)==m['completed']
    near(m['completion_rate_pct'],100*m['completed']/len(ids))
    for kind in ('All','ICV','HDV'):
        selected=[v for v in vs if kind=='All' or v['vehicle_type']==kind]
        assert len(selected)==m[kind]['n']
        if selected:
            for key,field in [('mean_waiting_s','waiting_time'),('mean_time_loss_s','time_loss')]:
                near(m[kind][key],sum(float(v[field] or 0) for v in selected)/len(selected))
    collisions=ET.parse(raw/'collisions.xml').getroot().findall('collision')
    icv=0
    for c in collisions:
        assert c.get('collider') in ids and c.get('victim') in ids
        icv+=any(vehicles[c.get(p)]['vehicle_type']=='ICV' for p in ('collider','victim'))
    assert len(collisions)==m['total_collisions'] and icv==m['icv_collisions']
    command=json.loads((raw/'simulation_command.json').read_text())
    geometry_record=raw/'runtime_network_geometry.json'
    if geometry_record.exists():
        geometry=json.loads(geometry_record.read_text())
        assert geometry['net_sha256']['exists']
        assert sha(geometry['net_sha256']['path'])==geometry['net_sha256']['sha256']
    if job.get('topology'):
        network=OUT/'topologies'/job['topology']/(job['topology']+('_signal' if job['method'] in ('Signal-Control','Max-Pressure') else '')+'.net.xml')
        assert str(network) in command
        proof=json.loads((EVIDENCE/(job['topology']+'_geometry_adapter.json')).read_text())
        assert sha(network)==proof['network_sha256'][network.name]
        assert network.stat().st_mtime<=json.loads((source/'started.json').read_text())['time']
    for flag,value in [('--collision.check-junctions','true'),('--time-to-teleport','-1'),('--device.emissions.probability','1.0')]:
        assert command[command.index(flag)+1]==value
    near(float(command[command.index('--step-length')+1]),.1 if job.get('severity') else .2)
    if job['method']=='Signal-Control' and not job.get('topology'):
        import io
        from scripts.stage12_signal import timing_xml
        frozen_plans=json.loads((ROOT/'stage12_evidence/signal_plans_frozen.json').read_text())
        assert sha(ROOT/'stage12_evidence/signal_tuning_table.json')==frozen_plans['table_sha256']
        parameters=tuple(frozen_plans['plans'][str(job['case'][0])]['parameters'])
        expected_timing=io.BytesIO();timing_xml(parameters,expected_timing)
        assert (raw/'signal_timing.add.xml').read_bytes()==expected_timing.getvalue()
    audit=json.loads((source/'command_audit.json').read_text())
    assert audit['HDV']==m['hdv_commands']==complete['hdv_control_commands']==0
    assert m['physical_audit']==dict(hdv_commands_zero=True,collision_check_junctions=True,time_to_teleport=-1,full_generated_denominator=True)
    fuel=read_rows(source/'fuel_per_vehicle.csv');fuel_ids={v['vehicle_id'] for v in fuel}
    assert len(fuel_ids)==len(fuel)
    unspawned={v['vehicle_id'] for v in vs if not v['depart']}
    assert fuel_ids|unspawned==ids and not fuel_ids&unspawned
    mass=sum(float(v['fuel_mg']) for v in fuel);distance=sum(float(v['distance_m']) for v in fuel)
    near(mass,m['total_fuel_mg']);near(distance,m['total_distance_m'])
    near(m['mean_fuel_ml_per_vehicle'],mass/740/len(ids))
    if distance:near(m['fuel_l_per_100km'],100*mass/740000/(distance/1000))
    assert m['fuel_abs_unit']=='mg' and m['emission_class']=='HBEFA3/PC_G_EU4'
    near(m['any3_per_1000_vehicles'],1000*m['any3_conflicts']/len(ids))
    assert m['geometry_validation_available']
    telemetry=m['exact_crn']
    assert all(isinstance(v,int) and v>=0 for v in telemetry.values())
    assert telemetry['wm_changed_choice_count']<=telemetry['wm_ranked_clusters']
    assert telemetry['wm_changed_choice_count']==sum(telemetry[k] for k in ('wm_vetoed_count','wm_promoted_count','wm_reranked_count'))
    shield_counts=None
    if job.get('severity') and job['method'] in ('V6','V6-noOcc'):
        from scripts.stage13_protocol import LEVELS
        channel=json.loads((source/'perception_channel.json').read_text());k=round(LEVELS[job['severity']][2]/.1)
        assert channel['observation_delay_steps']==channel['actuation_delay_steps']==k
        stats=channel['statistics'];assert stats.get('observation_age_steps_sum',0)==k*stats.get('observation_frames',0)
        assert stats['commands_issued']==stats.get('commands_delivered',0)+stats.get('commands_to_departed_dropped',0)+channel['pending_commands_at_end']
        assert 0<=m['shield_fallback_rate_pct']<=100
        shield_counts=verify_shield_fallback(source,m)
    if job.get('topology'):
        transfer=json.loads((source/'transfer_protocol.json').read_text()) if (source/'transfer_protocol.json').exists() else None
        if job['method']=='V6':assert transfer and not transfer['exact_crn_enabled'] and not transfer['conformal_recalibration']
    if job['group']=='canonical':
        assert all(m['stage12_equivalence'][k] for k in ('vehicle_outcomes_exact','total_collisions_exact','icv_collisions_exact','any3_exact'))
    copy=json.loads((source/'copy_verification.json').read_text());assert copy['verified']
    if raw_hashes:
        for relative,digest in copy['sha256'].items():assert uncompressed_sha(source/relative)==digest,relative
        for name,digest in m['source_sha256'].items():assert uncompressed_sha(raw/name)==digest,name
        verify_kinematics(raw,m)
    return dict(id=job['id'],metrics_sha256=sha(d/'metrics.json'),route_sha256=m['route_sha256'],generated=len(ids),completed=m['completed'],
        total_collisions=len(collisions),icv_collisions=icv,hdv_only_collisions=len(collisions)-icv,
        any3_conflicts=m['any3_conflicts'],raw_hashes_verified=raw_hashes,reused_from=complete.get('reused_from'),
        trajectory_bytes_exact=m.get('stage12_equivalence',{}).get('trajectory_bytes_exact'),
        kinematics_independently_recomputed=raw_hashes,shield_fallback_counts=shield_counts)

def verification_worker_init():
    environment();memory_gate()

def verification_task(item):
    job,raw_hashes=item
    try:return verify_episode(job,raw_hashes),None
    except Exception as error:return None,dict(id=job['id'],error=repr(error))

def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');p.add_argument('--quick',action='store_true');p.add_argument('--workers',type=int,default=4);a=p.parse_args();assert 1<=a.workers<=4
    environment();memory_gate();plan=json.loads((EVIDENCE/'protocol.json').read_text());jobs=plan['jobs']
    expected=dict(canonical=552,representative=240,ablation=300,dev_reference=8,peak_showcase=2,
        **{f'dev_{i}':8 for i in range(6)},**{f'stress_{s}':60 for s in ('tidal70','tidal80','left50')},
        **{f'robust_{s}':60 for s in ('L0_Ideal','L1_NoiseOnly','L2_Delay100_Noise','L3_Delay200_Noise')},
        **{'topology_Topo-A':75,'topology_Topo-B':75})
    assert dict(collections.Counter(j['group'] for j in jobs))==expected
    assert len({j['id'] for j in jobs})==len(jobs)==1720
    errors=[];missing=[];reports=[];ready=[]
    for job in jobs:
        if not (OUT/job['group']/case_name(job['case'])/job['method']/'complete.json').exists():missing.append(job['id'])
        else:ready.append((job,not a.quick))
    def collect(results):
        for index,(report,error) in enumerate(results,1):
            if error:errors.append(error)
            else:reports.append(report)
            if index%100==0:print(f'Independent episode verification: {index}/{len(ready)}',flush=True)
    if a.workers==1:collect(map(verification_task,ready))
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context('spawn'),initializer=verification_worker_init) as pool:
            collect(pool.map(verification_task,ready,chunksize=1))
    paired_routes=collections.defaultdict(set)
    for report in reports:paired_routes[report['id'].rsplit('/',1)[0]].add(report['route_sha256'])
    for case,digests in paired_routes.items():
        if len(digests)!=1:errors.append(dict(id=case,error='Methods do not share identical frozen route bytes'))
    rolling_verified=0
    if not a.partial:
        try:
            derived=json.loads((EVIDENCE/'rolling_interweaving.json').read_text())
            rolling_jobs=[j for j in jobs if j['group'] in ('representative','ablation')]
            assert derived['complete'] and derived['expected_episodes']==len(rolling_jobs)==540
            assert set(derived['episodes'])=={j['id'] for j in rolling_jobs}
            for job in rolling_jobs:
                record=derived['episodes'][job['id']]
                ledger_path=EVIDENCE/'opportunities'/f"{case_name(job['case'])}.json"
                ledger=json.loads(ledger_path.read_text())
                metrics=json.loads((OUT/job['group']/case_name(job['case'])/job['method']/'metrics.json').read_text())
                assert record['source_trajectory_sha256']==metrics['source_sha256']['vehicle_trajectory.csv']
                assert record['ledger_sha256']==sha(ledger_path)
                assert record['denominator']==len(ledger['opportunities'])
                assert 0<=record['count']<=record['denominator']
                if record['denominator']:near(record['rate_pct'],100*record['count']/record['denominator'])
                else:assert record['rate_pct'] is None
                rolling_verified+=1
        except Exception as e:errors.append(dict(id='rolling_interweaving',error=repr(e)))
    frozen=json.loads((ROOT/'stage12_evidence/frozen_before_eval.json').read_text())['files'];frozen_errors=[]
    for relative,digest in frozen.items():
        local=ROOT/relative
        if not local.exists():local=SOURCE/relative
        if not local.exists() or sha(local)!=digest:frozen_errors.append(relative)
    evidence_errors=[]
    for path in EVIDENCE.rglob('*.json'):
        try:finite(json.loads(path.read_text()))
        except (ValueError,AssertionError) as e:evidence_errors.append(dict(path=str(path.relative_to(ROOT)),error=repr(e)))
    result=dict(passed=not errors and not frozen_errors and not evidence_errors and (a.partial or not missing),complete=not missing,
        registered=len(jobs),verified=len(reports),missing=missing,errors=errors,frozen_input_count=len(frozen),
        rolling_interweaving_records_verified=rolling_verified,
        frozen_input_errors=frozen_errors,nonfinite_evidence_errors=evidence_errors,raw_hashes_verified=not a.quick,episodes=reports,
        identical_within_case_routes_verified=all(len(v)==1 for v in paired_routes.values()),
        verifier_sha256=sha(__file__),protocol_sha256=sha(EVIDENCE/'protocol.json'),verification_workers=a.workers)
    write(EVIDENCE/('results_partial_verification.json' if a.partial else 'results_verification.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('episodes','missing')},indent=2))
    sys.exit(0 if result['passed'] else 1)

if __name__=='__main__':main()
