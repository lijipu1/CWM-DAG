import hashlib
import json
from pathlib import Path

import pytest


def test_only_measured_roots_from_the_restored_policy_and_training_pool_are_accepted(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from wmrl_train_mastery import parent_rollout_inputs

    root = 'a' * 64
    path = tmp_path / 'returns.json'
    def write(checkpoint, seeds):
        path.write_text(json.dumps(dict(behavior_checkpoint_sha256=checkpoint,
                                        cases=[dict(seed=s) for s in seeds])))

    def inputs(path, weight):
        return parent_rollout_inputs(path, weight, root, [1001, 1002], [1069])

    assert inputs(None, None) is None
    write(root, [1001, 1002])
    frozen = inputs(path, .02)
    assert frozen == dict(paired_rollout_plan=str(path), paired_rollout_weight=.02,
                          paired_rollout_plan_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for missing_path, weight in ((None, .02), (path, None), (path, 0), (path, float('nan')), (path, float('inf'))):
        with pytest.raises(ValueError):
            inputs(missing_path, weight)
    for checkpoint, seeds in (('b'*64, [1001]), (root, []), (root, [1002, 1002]), (root, [1069]), (root, [999])):
        write(checkpoint, seeds)
        with pytest.raises(ValueError):
            inputs(path, .02)
