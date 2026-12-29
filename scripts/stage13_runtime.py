"""Route freezing and runtime adapters scoped exclusively to Stage 13."""
from scripts.stage13_common import *
import xml.etree.ElementTree as ET

def demand(job):
    category=job.get('stress') or job.get('topology') or 'balanced'
    return OUT/'frozen_routes'/category/case_name(job['case'])

def config_for(case,directory,signal=False,job=None):
    import yaml
    # Restore the connected movement domain when a worker moves from a T
    # topology back to the original four-way network.
    import src.traffic.config as traffic_config
    import src.traffic.route_generator as route_generator
    traffic_config.MOVEMENT_IDS=tuple(a+'_'+t for a in 'ESWN' for t in 'LSR')
    route_generator.MOVEMENT_IDS=traffic_config.MOVEMENT_IDS
    if 'scripts.stage13_geometry_adapter' in sys.modules:
        sys.modules['scripts.stage13_geometry_adapter'].restore()
    job=job or {};template=SOURCE/'outputs/stage8_official_validation/f800_p0.1_s42/G0_Statutory/pair/controlled_config.yaml'
    raw=yaml.safe_load(template.read_text())
    raw.update(target_vehicles_per_hour=case[0],icv_penetration=case[1],seed=case[2])
    raw['route_generation']['random_seed']=case[2]
    raw['paths'].update(route_file=str(directory/'demand/traffic.rou.xml'),
        generation_summary=str(directory/'demand/traffic_generation_summary.json'),
        output_dir=str(directory/'controlled'),
        net_file=str(ROOT/('data/sumo/chongqing_full_signal82.net.xml' if signal else 'data/sumo/chongqing_full.net.xml')))
    stress=job.get('stress')
    if stress:
        ew=.7 if stress=='tidal70' else .8 if stress=='tidal80' else .5
        turns={'L':.5,'S':.35,'R':.15} if stress=='left50' else dict(L=1/3,S=1/3,R=1/3)
        raw['movement_probabilities']={a+'_'+t:(ew/2 if a in 'EW' else (1-ew)/2)*p for a in 'ESWN' for t,p in turns.items()}
    if job.get('severity'):
        raw['simulation_step']=.1
        timing=raw['rule_baseline']['overrides'].setdefault('timing',{})
        timing.update(vehicle_decision_interval=.2,roadside_decision_interval=.2)
    if job.get('topology'):
        from scripts.stage13_topology import adapt_config
        raw=adapt_config(raw,job,signal)
    return raw

def prepare_routes(job):
    import yaml
    directory=demand(job);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'freeze.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        manifest=directory/'manifest.json'
        if manifest.exists():
            m=json.loads(manifest.read_text());assert all(sha(directory/'demand'/n)==h for n,h in m['sha256'].items());return m
        (directory/'demand').mkdir(exist_ok=True)
        source=SOURCE/'outputs/stage12_trc_final/frozen_routes'/case_name(job['case'])
        raw=config_for(job['case'],directory,False,job)
        path=directory/'config.yaml';path.write_text(yaml.safe_dump(raw,sort_keys=False))
        if not job.get('stress') and not job.get('topology') and (source/'manifest.json').exists():
            original=json.loads((source/'manifest.json').read_text())
            for name,h in original['sha256'].items():
                shutil.copyfile(source/'demand'/name,directory/'demand'/name)
                assert sha(directory/'demand'/name)==h
            provenance=str(source)
        else:
            from src.traffic.config import load_traffic_config
            from src.traffic.route_generator import generate_routes
            generate_routes(load_traffic_config(path,ROOT));provenance='TrafficConfig/generate_routes'
        m=dict(case=job['case'],source=provenance,sha256={p.name:sha(p) for p in (directory/'demand').iterdir()},
            generated_population=len(ET.parse(directory/'demand/traffic.rou.xml').getroot().findall('vehicle')))
        write(manifest,m);return m

def safety_command(command,output,job=None):
    from scripts.stage12_benchmark import safety_command as original
    command=original(command,output)
    if (job or {}).get('emissions',True):
        command+=['--device.emissions.probability','1.0','--emissions.volumetric-fuel','false']
    write(output/'simulation_command.json',command)
    return command

def run_passive(root,config,method,case,directory,command_guard,profile=False,job=None):
    if job and job.get('topology'):
        from scripts.stage13_topology import run_passive as generic
        return generic(root,config,method,case,directory,command_guard,job)
    from scripts.stage12_signal_runtime import run_passive as original
    return original(root,config,method,case,directory,
        lambda command,output:command_guard(command,output,job),profile=profile)
