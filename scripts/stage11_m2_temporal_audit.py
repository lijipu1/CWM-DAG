"""Independently verify registration precedes every newly executed official run."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_benchmark import EVIDENCE,OUT,sha,write,case_name
from scripts.stage11_m2_metrics import METHODS,REUSED
from scripts.stage11_resources import protect_worker,wait_for_memory


def verify():
    protect_worker();wait_for_memory()
    freeze=EVIDENCE/'frozen_before_m2_eval.json';frozen=json.loads(freeze.read_text())
    plan=frozen['plan'];rows=[]
    for case in plan['evaluation']:
        for method in METHODS:
            if method in REUSED:continue
            directory=OUT/'m2_sota'/case_name(case)/method
            start=json.loads((directory/'started.json').read_text())
            done=json.loads((directory/'complete.json').read_text())
            assert start['time']>=frozen['created_at'],str(directory)
            assert start['benchmark_sha256']==frozen['files']['scripts/stage11_m2_benchmark.py']
            assert start['controller_sha256']==done['controller_sha256']==frozen['files']['src/control/conflict_gap_controller.py']
            rows.append(dict(case=case,method=method,seconds_after_freeze=start['time']-frozen['created_at'],
                started_sha256=sha(directory/'started.json'),complete_sha256=sha(directory/'complete.json')))
    assert len(rows)==702
    result=dict(passed=True,new_official_runs=len(rows),all_new_runs_started_after_freeze=True,
        minimum_seconds_after_freeze=min(r['seconds_after_freeze'] for r in rows),
        frozen_manifest_sha256=sha(freeze),audit_source_sha256=sha(Path(__file__)),rows=rows)
    write(EVIDENCE/'m2_temporal_provenance.json',result)
    return result


if __name__=='__main__':print(json.dumps({k:v for k,v in verify().items() if k!='rows'}))
