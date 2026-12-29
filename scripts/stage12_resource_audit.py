"""Audit observed resource samples without erasing historical violations."""
from pathlib import Path
from collections import Counter
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_benchmark import write,EVIDENCE


def audit():
    protect_worker();wait_for_memory()
    violations=[];samples=0;minimum=None;maximum=0;maximum_trainers=0;peaks={str(i):0 for i in (1,2,3)}
    frozen=EVIDENCE/'frozen_before_eval.json'
    registration=json.loads(frozen.read_text()) if frozen.exists() else {}
    official_start=registration.get('time')
    phases=[dict(**phase,samples=0,minimum_available_kb=None,violations=[])
            for phase in registration.get('phase_freezes',[])]
    official_samples=0;official_violations=[]
    with (EVIDENCE/'resource_samples.jsonl').open() as f:
        for line in f:
            try:r=json.loads(line)
            except json.JSONDecodeError:continue # A concurrent append may be incomplete.
            samples+=1;memory=r['available_kb'];minimum=memory if minimum is None else min(minimum,memory)
            counts=Counter(w['devices'] for w in r['workers'] if w.get('devices') in ('1','2','3'))
            trainers=Counter(w['devices'] for w in r['workers'] if w.get('devices') in ('1','2','3') and w.get('training'))
            maximum=max(maximum,sum(counts.values())-sum(trainers.values()))
            maximum_trainers=max(maximum_trainers,sum(trainers.values()))
            reasons=[]
            if memory<48_000_000:reasons.append('memory_below_floor')
            if sum(counts.values())>6 or any(n>2 for n in counts.values()):reasons.append('evaluation_worker_limit')
            if any(n>1 or counts[device]>1 for device,n in trainers.items()):reasons.append('training_device_not_exclusive')
            for w in r['workers']:
                if w.get('oom')!=800:reasons.append('oom_score_adj')
                if w.get('devices') not in ('','1','2','3','1,2,3'):reasons.append('device_mask')
                if w.get('fraction')!='0.22' or w.get('preallocate')!='false':reasons.append('memory_environment')
            violation=dict(time=r['time'],reasons=sorted(set(reasons)),counts=dict(counts),trainers=dict(trainers))
            if reasons:violations.append(violation)
            if official_start is not None and r['time']>=official_start:
                official_samples+=1
                if reasons:official_violations.append(violation)
            for phase in phases:
                if r['time']>=phase['time'] and (phase['end_time'] is None or r['time']<phase['end_time']):
                    phase['samples']+=1
                    prior=phase['minimum_available_kb']
                    phase['minimum_available_kb']=memory if prior is None else min(prior,memory)
                    if reasons:phase['violations'].append(violation)
            for row in r.get('device_memory','').splitlines():
                values=[v.strip() for v in row.split(',')]
                if len(values)>=2 and values[0] in peaks:
                    peaks[values[0]]=max(peaks[values[0]],int(values[1]))
    for phase in phases:phase['passed']=phase['samples']>0 and not phase['violations']
    result=dict(sample_count=samples,minimum_available_kb=minimum,maximum_eval_workers=maximum,
        maximum_trainers=maximum_trainers,device_peak_mib=peaks,observed_resource_compliance_passed=samples>0 and not violations,
        official_after_freeze=dict(start_time=official_start,samples=official_samples,violations=official_violations,
            passed=official_samples>0 and not official_violations if official_start is not None else None),
        evaluation_phases=phases,
        all_evaluation_phases_passed=all(p['passed'] for p in phases) if phases else None,
        violating_samples=violations,interpretation='Historical violations remain failures. The latest freeze window does not replace earlier primary-grid or training windows; all evaluation phase windows and the entire history remain reported.')
    write(EVIDENCE/'resource_audit_current.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='violating_samples'}))
    return result


if __name__=='__main__':audit()
