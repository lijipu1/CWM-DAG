"""Offline training-only audit. Never imported by the online controller."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.tail_causal_tracer import chains_for_pair, plan_rows
from scripts.tail_attribution import analyse

TRAIN = ((800, .6, 1001), (1000, .8, 1002), (1200, 1., 1003),
         (1400, .6, 1004), (1400, 1., 1008))
E = ROOT / 'stage7_evidence'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''): h.update(b)
    return h.hexdigest()

def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def baseline():
    E.mkdir(exist_ok=True)
    if (E/'before.json').exists(): return
    old = json.loads((ROOT/'stage6_evidence/before.json').read_text())
    assets = {p: sha(ROOT/p) for p in old['assets']}
    assert assets == old['assets']
    other = ROOT.parent/'traffic_control_v348_training_linux_20261103/v348_v235'
    gates = ('src/evaluation/paired_penetration.py', 'src/evaluation/individual_regression.py',
             'src/training/v39_supervision.py', 'configs/historical_v348.yaml',
             'scripts/run_conflict_gap_matrix.py')
    write(E/'before.json', dict(time=time.time(), head=subprocess.check_output(
        ['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(), assets=assets,
        gates={p:sha(ROOT/p) for p in gates},
        evidence={str(p.relative_to(ROOT)):sha(p) for i in range(1,7)
                  for p in (ROOT/f'stage{i}_evidence').rglob('*') if p.is_file()},
        protected_head=subprocess.check_output(['git','-C',str(other),'rev-parse','HEAD'],text=True).strip(),
        protected_status=subprocess.check_output(['git','--no-optional-locks','-C',str(other),
            'status','--porcelain=v1','--untracked-files=all'],text=True),
        data_stat=dict(mtime_ns=Path('/data').stat().st_mtime_ns,ctime_ns=Path('/data').stat().st_ctime_ns)))

def main():
    baseline()
    selection=json.loads((ROOT/'stage6_evidence/selection.json').read_text())
    records=[]
    for flow,pen,seed in TRAIN:
        for arm in ('G0_Statutory','G1_MultiScaleCPDAG',selection['llm']):
            pair=ROOT/f'outputs/stage6_paired_v1/train/f{flow}_p{pen:g}_s{seed}'/arm/'pair'
            with (pair/'paired_vehicle_deltas.csv').open() as f: deltas=list(csv.DictReader(f))
            tails=[r for r in deltas if r['vehicle_type']=='ICV' and
                   max(float(r['time_loss_delta']),float(r['waiting_time_delta']))>2.]
            logs=plan_rows(pair,{r['vehicle_id'] for r in tails})
            cards=chains_for_pair(pair,top=len(tails))
            by_id={c['_ids'][c['subject']]:c for c in cards}
            details=[]
            kinds={r['vehicle_id']:r['vehicle_type'] for r in deltas}
            for i,r in enumerate(tails):
                vid=r['vehicle_id']; rows=logs.get(vid,[])
                slow=[p for p in rows if p['speed']<.5 and not p['inside_conflict_zone']]
                delayed=[p for p in rows if p['planned_entry_time']-p['free_flow_entry_time']>.25]
                blockers=Counter()
                for p in delayed:
                    ids=p.get('binding_vehicle_ids',json.loads(p['precedence_vehicle_ids']))
                    blockers['+'.join(sorted({kinds.get(b,'unknown') for b in ids})) or 'none']+=1
                card=by_id.get(vid)
                if card: card={k:v for k,v in card.items() if k not in ('_ids','pair')}
                details.append(dict(subject=f'v{i}',movement=r['movement_id'],
                    waiting_delta_s=float(r['waiting_time_delta']),time_loss_delta_s=float(r['time_loss_delta']),
                    planned_steps=len(rows),certificate_steps=sum(bool(p['certificate']) for p in rows),
                    uncertified_stopped_steps=sum(not p['certificate'] for p in slow),
                    stopped_distance_range_m=([min(p['distance_to_stop_line'] for p in slow),
                                              max(p['distance_to_stop_line'] for p in slow)] if slow else None),
                    first_delayed_observation=({k:delayed[0][k] for k in ('simulation_time','distance_to_stop_line',
                        'speed','certificate','planned_entry_time','free_flow_entry_time')} if delayed else None),
                    blocker_class_steps=dict(blockers),causal_card=card,
                    release_reason='unknown: legacy logs do not identify each deferral reason'))
            record=dict(case=[flow,pen,seed],arm=arm,over_2s_count=len(tails),vehicles=details,
                        time_loss_attribution=analyse(pair,2.))
            records.append(record)
            print(json.dumps(dict(case=record['case'],arm=arm,tails=len(tails))),flush=True)
    write(E/'train_tail_diagnosis.json',dict(training_only=True,records=records,
        limitations=['Trajectory association is not a causal intervention.',
            'Legacy deferral reasons and admission proxies were not logged; no exact attribution is invented.',
            'All paired scoring tails retained, including subjects without complete junction entries.',
            'Causal-card aliases are local to each card; subject aliases are local to each episode.']))

if __name__=='__main__': main()
