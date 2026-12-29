"""Accept faster inference only after exact per-episode trajectory verification."""
from scripts.stage13_common import *

def guarded_run(implementation,job,**kwargs):
    key=job['group']+'/'+case_name(job['case'])+'/'+job['method']
    lock=OUT/'episode_locks'/hashlib.sha256(key.encode()).hexdigest();lock.parent.mkdir(exist_ok=True)
    trial=job['group']=='canonical' and job['method'] in ('PPO','MAPPO','SAC') and os.environ.get('JAX_PLATFORMS')=='cpu'
    rejected=OUT/'numerical_equivalence_rejected'/case_name(job['case'])/job['method']
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        final=OUT/job['group']/case_name(job['case'])/job['method']
        if (final/'complete.json').exists():return json.loads((final/'complete.json').read_text())
        from scripts.stage13_identical_reuse import reuse
        if reuse(job):return json.loads((final/'complete.json').read_text())
        if trial and (rejected/'complete.json').exists():return None
        result=implementation(job,**kwargs)
        if trial:
            final=OUT/job['group']/case_name(job['case'])/job['method']
            metrics=json.loads((final/'metrics.json').read_text());checks=metrics['stage12_equivalence']
            record=dict(case=job['case'],method=job['method'],accepted=checks['passed'],checks=checks,
                metrics_sha256=sha(final/'metrics.json'),criterion='Exact per-vehicle waiting/time-loss/completion, collisions, Any-3 and trajectory bytes. Any discrepancy requires the original inference backend.',
                inference_backend='cpu',outcome_selection=False)
            if not checks['passed']:
                rejected.parent.mkdir(parents=True,exist_ok=True);final.rename(rejected)
                record['rejected_raw_path']=str(rejected.relative_to(ROOT))
            write(EVIDENCE/'numerical_equivalence'/case_name(job['case'])/(job['method']+'.json'),record)
        return result
