"""Seal pre-evaluation inputs and independently validate every cached observation."""
import json,sys,subprocess,platform,importlib.metadata as md,csv,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage10_benchmark import CASES,TRAIN_RL,SOTA,ABLATIONS,EVIDENCE,source_pair,case_name,sha,write,gap_config
UNCHANGED=('NonCoop-Rule','VTL-Phase','CGC-Statutory','PPO','MAPPO','SAC','DreamerV3-Actor')
def cached(item):
    from src.evaluation.paired_penetration import _vehicle_manifest
    c,m=item;src=ROOT/'stage9_evidence/metrics'/case_name(c)/(m+'.json');r=json.loads(src.read_text());d=Path(r['source'])
    previous_hashes=r.get('source_sha256',{})
    for n,h in previous_hashes.items():assert sha(d/n)==h,(m,c,n)
    # Some historical caches did not store source hashes. Record them now without
    # pretending they were recorded in Stage 9; exact row totals are recomputed.
    r['source_sha256']={n:sha(d/n) for n in ('vehicle_summary.csv','vehicle_trajectory.csv','ssm.xml','collisions.xml')}
    with (d/'vehicle_summary.csv').open() as f:rows=list(csv.DictReader(f))
    with (source_pair(c)/'native_baseline/vehicle_summary.csv').open() as f:native=list(csv.DictReader(f))
    assert _vehicle_manifest(rows)==_vehicle_manifest(native),(m,c,'manifest')
    assert sha(d.parent/'demand/traffic.rou.xml')==r['route_sha256']==sha(source_pair(c)/'demand/traffic.rou.xml')
    assert '<collision.check-junctions value="true"/>' in (d/'collisions.xml').read_text()
    assert r['hdv_control_commands']==0
    from scripts.stage9_metrics import enrich
    enrich(r,d)
    write(EVIDENCE/'metrics'/case_name(c)/(m+'.json'),r)
    return dict(case=c,method=m,source=str(src),source_sha256=sha(src),historical_source_hashes_present=bool(previous_hashes),current_source_sha256=r['source_sha256'],vehicle_manifest_identity=True,route_sha256=r['route_sha256'])
def main():
    assert not (EVIDENCE/'frozen_before_eval.json').exists()
    audit=EVIDENCE/'cached_stage9_audit.json'
    if audit.exists():
        cache=json.loads(audit.read_text());assert len(cache)==252
    else:
        with ThreadPoolExecutor(max_workers=24) as pool:cache=list(pool.map(cached,[(c,m) for c in CASES for m in UNCHANGED]))
        write(audit,cache)
    from src.control.conflict_gap_controller import ConflictGapConfig
    from dataclasses import asdict
    configs={m:asdict(ConflictGapConfig.from_mapping(gap_config(m))) for m in tuple(dict.fromkeys(SOTA+ABLATIONS))}
    freeze8=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())
    files=list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').rglob('*.yaml'))+[ROOT/'scripts/stage10_benchmark.py',ROOT/'scripts/stage10_batch.py']
    for cfg in configs.values():
        for k,v in cfg.items():
            if k.endswith('_path') and v:
                p=Path(v);files.append(p if p.is_absolute() else ROOT/p)
    files.append(Path(freeze8['checkpoint']['path']))
    routes={case_name(c):dict(route_sha256=sha(source_pair(c)/'demand/traffic.rou.xml'),generation_summary_sha256=sha(source_pair(c)/'demand/traffic_generation_summary.json')) for c in CASES}
    packages={n:md.version(n) for n in ['jax','jaxlib','numpy','scipy','matplotlib','libsumo']}
    write(EVIDENCE/'frozen_before_eval.json',dict(schema='stage10_pre_eval_v1',frozen_at_unix=time.time(),baseline_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files)) if p.is_file()},effective_gap_configs=configs,checkpoint=freeze8['checkpoint'],routes=routes,train_cases=TRAIN_RL,official_cases=CASES,operator_selection={'decision':'Retain pre-existing Stage 8 training-selected operators; no Stage 10 reselection or evolution.','evaluation_used_for_selection':False,'source_freeze_sha256':sha(ROOT/'stage8_evidence/frozen_before_eval.json')},python=sys.version,executable=sys.executable,packages=packages,platform=platform.platform(),cpu_workers=24,device_shards={str(i):CASES[i::4] for i in range(4)},integrity='Full population; original physical gates; no vehicle-ID policy features; no online native trajectory access.'))
if __name__=='__main__':main()
