"""Observation-only measurements, full generated denominators, raw provenance."""
from scripts.stage13_common import *
import csv, math, gzip, xml.etree.ElementTree as ET

def read_rows(path):
    path=Path(path)
    with (path.open() if path.exists() else gzip.open(str(path)+'.gz','rt')) as f:
        return list(csv.DictReader(f))

@contextmanager
def emissions(enabled=True):
    import libsumo
    original=libsumo.start
    def start(*a,**kw):
        result=original(*a,**kw)
        if enabled:
            # This setter changes the emission calculation only. Vehicle
            # acceleration, following, lane-changing and route bytes are intact.
            for kind in ('ICV','HDV'):
                libsumo.vehicletype.setEmissionClass(kind,'HBEFA3/PC_G_EU4')
                assert libsumo.vehicletype.getEmissionClass(kind)=='HBEFA3/PC_G_EU4'
        return result
    libsumo.start=start
    try: yield
    finally: libsumo.start=original

def extract(directory,job,result,controllers):
    import numpy as np
    d=directory/'pair/controlled';rows=read_rows(d/'vehicle_summary.csv')
    trajectory=read_rows(d/'vehicle_trajectory.csv')
    metrics={'case':job['case'],'method':job['method'],'group':job['group'],
        'generated_population':len(rows),'completed':sum(r['completed']=='True' for r in rows),
        'completion_rate_pct':100*sum(r['completed']=='True' for r in rows)/len(rows),
        'hdv_commands':result['hdv_control_commands'],'icv_collisions':result['icv_collisions'],
        'total_collisions':result['total_collisions'],'terminated_early':result['terminated_early'],
        'simulation_step_s':.1 if job.get('severity') else .2,
        'source_sha256':{n:sha(d/n) for n in ('vehicle_summary.csv','vehicle_trajectory.csv','collisions.xml','ssm.xml')},
        'route_sha256':result['route_sha256'],
        'hourly_throughput_vph':6*sum(60<=float(r['arrival'] or -1)<660 for r in rows)}
    for kind in ('All','ICV','HDV'):
        selected=[r for r in rows if kind=='All' or r['vehicle_type']==kind]
        vals=[float(r['waiting_time'] or 0) for r in selected]
        metrics[kind]={'n':len(selected),'mean_waiting_s':float(np.mean(vals)) if vals else None,
            'mean_time_loss_s':float(np.mean([float(r['time_loss'] or 0) for r in selected])) if vals else None,
            'p95_waiting_s':float(np.quantile(vals,.95)) if vals else None,
            'p99_waiting_s':float(np.quantile(vals,.99)) if vals else None}
    last={};sums={k:[0.,0] for k in ('All','ICV','HDV')};harsh=emergency=harsh_samples=emergency_samples=0
    for r in trajectory:
        t=float(r['simulation_time']);vid=r['vehicle_id'];a=float(r['acceleration']);kind=r['vehicle_type']
        old=last.get(vid);contiguous=old is not None and abs(t-old[0]-metrics['simulation_step_s'])<1e-6
        h=a < -3.;e=a <= -4.4
        harsh+=h and not (contiguous and old[3]);emergency+=e and not (contiguous and old[4])
        harsh_samples+=h;emergency_samples+=e
        distance=r.get('distance_to_stop_line','')
        zone=r.get('inside_target_junction')=='True' or (distance!='' and 0<=float(distance)<=150.)
        if contiguous and zone and old[2]:
            jerk=abs(a-old[1])/(t-old[0])
            for k in ('All',kind):sums[k][0]+=jerk;sums[k][1]+=1
        last[vid]=(t,a,zone,h,e)
    for k,(total,count) in sums.items():
        metrics[k].update(mean_abs_jerk_mps3=total/count if count else None,jerk_sum=total,jerk_samples=count)
    metrics.update(harsh_brakes_lt_3_0=int(harsh),emergency_brakes_le_4_4=int(emergency),
        harsh_braking_samples=int(harsh_samples),emergency_braking_samples=int(emergency_samples))
    fuel=[]
    if job.get('emissions',True):
        trips=ET.parse(d/'tripinfo.xml').getroot().findall('tripinfo');known={r['vehicle_id'] for r in rows}
        for t in trips:
            em=t.find('emissions');assert em is not None,'Missing emissions trip device'
            assert t.get('id') in known
            fuel.append(dict(vehicle_id=t.get('id'),fuel_mg=float(em.get('fuel_abs')),distance_m=float(t.get('routeLength'))))
        assert len({r['vehicle_id'] for r in fuel})==len(fuel)
        observed={r['vehicle_id'] for r in fuel};unspawned={r['vehicle_id'] for r in rows if not r['depart']}
        assert observed|unspawned==known,'Missing fuel rows for spawned vehicles'
        mass=sum(r['fuel_mg'] for r in fuel);distance=sum(r['distance_m'] for r in fuel)
        metrics.update(mean_fuel_ml_per_vehicle=mass/740/len(rows),fuel_l_per_100km=100*mass/740000/(distance/1000) if distance else None,
            total_fuel_mg=mass,total_distance_m=distance,fuel_observed_vehicles=len(fuel),fuel_unspawned_vehicles=len(unspawned),
            fuel_right_censored=metrics['completed']<len(rows),emission_class='HBEFA3/PC_G_EU4',fuel_abs_unit='mg')
        with (directory/'fuel_per_vehicle.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['vehicle_id','fuel_mg','distance_m']);writer.writeheader();writer.writerows(fuel)
    from src.evaluation.surrogate_safety import summarize_geometry_validated_ssm
    import yaml
    raw=yaml.safe_load((directory/'pair/controlled_config.yaml').read_text())
    geometry_root=OUT/'topologies'/job['topology'] if job.get('topology') else ROOT
    safety=summarize_geometry_validated_ssm(d/'ssm.xml',trajectory_path=d/'vehicle_trajectory.csv',
        movement_map_path=ROOT/raw['paths']['movement_map'],
        conflict_matrix_path=geometry_root/'data/metadata/junction_82_conflict_matrix.json',
        net_path=ROOT/raw['paths']['net_file'],
        vehicle_types={r['vehicle_id']:r['vehicle_type'] for r in rows},begin_time=0.,end_time=840.)
    metrics['any3_conflicts']=safety['critical_encounter_count']
    metrics['any3_per_1000_vehicles']=1000*metrics['any3_conflicts']/len(rows)
    metrics['geometry_validation_available']=safety['geometry_validation_available']
    stats={}
    if controllers:stats=dict(getattr(controllers[0],'reciprocal_stats',{}))
    metrics['exact_crn']={k:int(stats.get(k,0)) for k in ('wm_ranked_clusters','wm_changed_choice_count','wm_vetoed_count','wm_reranked_count','wm_promoted_count','wm_physical_fallback','wm_unavailable')}
    metrics['reciprocal_stats']=stats
    # Pair denominators are offline measurements only, never controller input.
    metrics['rolling_interweaving']=None
    ledger=ROOT/'stage12_evidence/opportunities'/f'{case_name(job["case"])}.json'
    if job['group']=='canonical' and ledger.exists():
        from scripts.stage10_metrics import passages
        opportunities=json.loads(ledger.read_text())['opportunities'];passage=passages(trajectory,opportunities)
        rolling=sum(all(p['entered'] and p['cleared'] and p['minimum_speed_mps'] is not None and p['minimum_speed_mps']>=3
            for p in (passage[(u,a,b,i)],passage[(v,b,a,i)])) for u,v,a,b,i in opportunities)
        metrics['rolling_interweaving']=dict(count=rolling,denominator=len(opportunities),rate_pct=100*rolling/len(opportunities) if opportunities else None)
    for label,predicate in [('left_turn',lambda r:r.get('movement_id','').endswith('_L')),
                            ('minor_approach',lambda r:r.get('movement_id','')[:1] in ('N','S'))]:
        selected=[r for r in rows if predicate(r)]
        metrics[label+'_mean_waiting_s']=sum(float(r['waiting_time'] or 0) for r in selected)/len(selected) if selected else None
    if job['group']=='canonical':
        master=json.loads((SOURCE/'stage12_evidence/trc_stage12_master_results.json').read_text())
        old=next(r for r in master['scenarios'][job['method']] if r['case']==job['case'])
        old_dir=Path(old['source']);old_rows=read_rows(old_dir/'vehicle_summary.csv')
        fields=('vehicle_id','vehicle_type','waiting_time','time_loss','completed')
        equality=sorted(tuple(r[k] for k in fields) for r in rows)==sorted(tuple(r[k] for k in fields) for r in old_rows)
        metrics['stage12_equivalence']=dict(vehicle_outcomes_exact=equality,
            total_collisions_exact=metrics['total_collisions']==old['collisions'],
            icv_collisions_exact=metrics['icv_collisions']==old['icv_collisions'],
            any3_exact=metrics['any3_conflicts']==old['critical_any3'],
            trajectory_bytes_exact=metrics['source_sha256']['vehicle_trajectory.csv']==old['source_sha256']['vehicle_trajectory.csv'])
        metrics['stage12_equivalence']['passed']=all(metrics['stage12_equivalence'].values())
    cmd=json.loads((d/'simulation_command.json').read_text())
    assert abs(float(cmd[cmd.index('--step-length')+1])-metrics['simulation_step_s'])<1e-12
    assert cmd[cmd.index('--time-to-teleport')+1]=='-1'
    assert cmd[cmd.index('--collision.check-junctions')+1]=='true'
    metrics['physical_audit']=dict(hdv_commands_zero=metrics['hdv_commands']==0,collision_check_junctions=True,time_to_teleport=-1,full_generated_denominator=True)
    write(directory/'metrics.json',metrics)
    return metrics

def compress_raw(directory):
    """Keep raw observations losslessly, remove only verified uncompressed copies."""
    d=directory/'pair/controlled'
    for path in list(d.glob('*.csv'))+[d/'ssm.xml',d/'fcd.xml']:
        if not path.exists():continue
        digest=sha(path);target=Path(str(path)+'.gz')
        with path.open('rb') as f,gzip.open(target,'wb',compresslevel=6 if path.name=='fcd.xml' else 1) as g:shutil.copyfileobj(f,g,1024*1024)
        h=hashlib.sha256()
        with gzip.open(target,'rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        assert h.hexdigest()==digest
        path.unlink()
