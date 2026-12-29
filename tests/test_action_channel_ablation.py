import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("action_ablation",
    Path(__file__).resolve().parents[1] / "scripts/run_action_channel_ablation.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("channel,column,value", [("priority", 1, .5), ("delay", 2, 0), ("speed", 3, 0)])
def test_only_selected_active_output_is_changed(channel, column, value):
    original = np.array([[.8, .4, .6, .7], [0, 0, 0, 0]], np.float32)
    expected = original.copy()
    expected[0, column] = value
    actual = module.ablate(original, [1, 0], channel).reshape(2, 4)
    np.testing.assert_array_equal(actual, expected)
    assert original[0, column] != value


def test_noop_is_byte_identical():
    original = np.array([.8, .4, .6, .7], np.float32)
    assert module.ablate(original, [1], "none").tobytes() == original.tobytes()


def test_nonfinite_input_is_rejected():
    with pytest.raises(ValueError):
        module.ablate([1, .5, np.nan, 0], [1], "delay")
