"""Reuse only equal-case, equal-configuration observations, retaining provenance."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *

def reuse(job):
    if job['group']!='ablation' or job['method']!='V6':return False
    from scripts.stage13_protocol import config
    if config('V6')!=config('CWM-DAG'):return False
    final=OUT/job['group']/case_name(job['case'])/job['method']
    for group in ('representative','canonical'):
        source=OUT/group/case_name(job['case'])/'CWM-DAG'
        if not (source/'complete.json').exists():continue
        result=json.loads((source/'complete.json').read_text())
        if result.get('reused_from'):source=ROOT/result['reused_from'];result=json.loads((source/'complete.json').read_text())
        metrics=json.loads((source/'metrics.json').read_text())
        assert metrics['case']==job['case'] and metrics['simulation_step_s']==.2
        expected=config('V6');expected['reciprocal_explore_seed']=job['case'][2]
        actual=json.loads((source/'gap_config.json').read_text())
        assert actual==expected,'Equal public configuration does not match the archived episode'
        assert sha(source/'metrics.json')==result['metrics_sha256']
        metrics.update(group=job['group'],method=job['method'],reused_from=str(source.relative_to(ROOT)))
        write(final/'metrics.json',metrics)
        result.update(method=job['method'],reused_from=str(source.relative_to(ROOT)),metrics_sha256=sha(final/'metrics.json'))
        write(final/'reuse_verification.json',dict(source=str(source.relative_to(ROOT)),case_equal=True,
            complete_control_configuration_equal=True,source_gap_config_sha256=sha(source/'gap_config.json'),
            explanation='Frozen-incumbent V6 and CWM-DAG have identical complete controller settings, routes, seed and physics. This is one simulation observation used in two registered comparisons, not an additional independent replicate.'))
        write(final/'complete.json',result);return True
    return False

if __name__=='__main__':
    environment()
    jobs=[j for j in json.loads((EVIDENCE/'protocol.json').read_text())['jobs'] if j['group']=='ablation' and j['method']=='V6']
    while True:
        pending=0
        for job in jobs:
            final=OUT/job['group']/case_name(job['case'])/job['method']
            if (final/'complete.json').exists():continue
            key=job['group']+'/'+case_name(job['case'])+'/'+job['method'];lock=OUT/'episode_locks'/hashlib.sha256(key.encode()).hexdigest()
            with lock.open('a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pending+=1;continue
                if not (final/'complete.json').exists() and not reuse(job):pending+=1
        if not pending:break
        time.sleep(10)
