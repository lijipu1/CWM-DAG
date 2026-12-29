import hashlib,json
import numpy as np
import pytest
from scripts.wmrl_adapt_action_dynamics import load_windows,sample_windows
from scripts.wmrl_prepare_intervention_windows import validate_source_manifest


def test_complete_source_population_rejects_omitted_vehicles_and_cases():
    rows=[dict(case_id='a',unobserved=0),dict(case_id='b',unobserved=0)]
    validate_source_manifest(rows,dict(episodes=2),2)
    for corrupt in ([rows[0]], [rows[0],rows[0]],
                    [rows[0],dict(case_id='b',unobserved=1)],
                    [rows[0],dict(case_id='b')]):
        with pytest.raises(ValueError):validate_source_manifest(corrupt,dict(episodes=2),2)


def test_full_window_integrity_and_training_holdout(tmp_path):
    rows=[]
    for i,seed in enumerate((1001,1006,1049)):
        path=tmp_path/f'{i}.npz'
        np.savez(path,x=np.full((32,2,30),i,np.float32),history_x=np.full((32,2,30),i-1,np.float32))
        rows.append(dict(path=path.name,seed=seed,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (tmp_path/'manifest.json').write_text(json.dumps(rows))
    (tmp_path/'protocol.json').write_text(json.dumps(dict(all_outcomes_retained=True,length=32,burnin=4,
        history_length=32,causal_history='signed',windows=3)))
    paths,report=load_windows(tmp_path)
    assert report['fitting']==2 and report['excluded_held']==1
    batch=sample_windows(paths,np.random.default_rng(3),20)
    assert batch['x'].shape==(32,20,2,30) and 1 not in batch['x']
    np.testing.assert_array_equal(batch['history_x'],batch['x']-1)
    rows[0]['seed']=1061;(tmp_path/'manifest.json').write_text(json.dumps(rows))
    with pytest.raises(ValueError,match='Development seed'):load_windows(tmp_path)
    rows[0]['seed']=1001;(tmp_path/'manifest.json').write_text(json.dumps(rows))
    (tmp_path/'1.npz').write_bytes(b'changed held file')
    with pytest.raises(ValueError,match='bytes changed'):load_windows(tmp_path)
