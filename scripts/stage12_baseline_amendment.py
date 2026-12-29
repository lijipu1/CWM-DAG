"""Document the baseline-only correction after unrelated RL training completed."""
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,sha,write
from scripts.stage11_resources import protect_worker,wait_for_memory
BASELINE='src/baselines/max_pressure_signal.py'


def validated_training_files():
    trained=json.loads((EVIDENCE/'training_frozen_inputs.json').read_text())
    changed={p:dict(before=h,after=sha(ROOT/p)) for p,h in trained['files'].items() if sha(ROOT/p)!=h}
    if not changed:return dict(trained['files'])
    expected={}
    for name,allowed in [('baseline_detector_amendment.json',BASELINE),
                         ('wm_admission_amendment.json','src/control/reciprocal_passby.py'),
                         ('wm_conservative_amendment.json','src/control/reciprocal_passby.py'),
                         ('wm_rankonly_amendment.json','src/control/reciprocal_passby.py'),
                         ('wm_config_amendment.json','scripts/stage12_config.py')]:
        path=EVIDENCE/name
        if not path.exists():continue
        amendment=json.loads(path.read_text())
        assert set(amendment['changes'])=={allowed}
        assert amendment['training_manifest_sha256']==sha(EVIDENCE/'training_frozen_inputs.json')
        assert all(sha(ROOT/p)==h for p,h in amendment['validation_sha256'].items())
        expected.update(amendment['changes'])
    assert changed==expected
    result=dict(trained['files']);result.update({p:r['after'] for p,r in changed.items()})
    return result


def main():
    protect_worker();wait_for_memory()
    destination=EVIDENCE/'baseline_detector_amendment.json';assert not destination.exists()
    trained=json.loads((EVIDENCE/'training_frozen_inputs.json').read_text())
    changed={p:dict(before=h,after=sha(ROOT/p)) for p,h in trained['files'].items() if sha(ROOT/p)!=h}
    assert set(changed)=={BASELINE},changed
    validations=['pressure_development_v2_gate.json','pressure_peak_v2_gate.json','signal_full_recording_equivalence_v2.json']
    assert all(json.loads((EVIDENCE/name).read_text())['passed'] for name in validations)
    assert '6 passed' in (EVIDENCE/'test_pressure_detectors.log').read_text()
    for method in ('PPO','MAPPO','SAC'):
        row=json.loads((EVIDENCE/'rl_training'/method/'complete.json').read_text())
        assert row['episodes']==24 and row['controller_sha256']==trained['controller_sha256']
    write(destination,dict(time=time.time(),changes=changed,
        training_manifest_sha256=sha(EVIDENCE/'training_frozen_inputs.json'),
        validation_sha256={str((EVIDENCE/name).relative_to(ROOT)):sha(EVIDENCE/name) for name in validations},
        controller_sha256=trained['controller_sha256'],
        reason='Correct Max-Pressure detection across short artificial road segments. The original broad training manifest remains immutable. No CWM-DAG controller, RL training implementation, model, checkpoint, configuration, or environment dependency changed.',
        execution_scope='The MaxPressureSignal object is instantiated only in the passive Max-Pressure baseline path. PPO, MAPPO and SAC execute the active ConflictGapController path. The baseline class may be imported but is never instantiated or stepped by those trainers.',
        supersedes_baseline_validation=['pressure_development_gate.json','signal_full_recording_equivalence.json'],
        prior_results_retained=True))
    validated_training_files()


if __name__=='__main__':main()
