from __future__ import annotations

import yaml
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_vehicle_dreamer_two_actor_action_contract() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "vehicle_dreamer.yaml").read_text(encoding="utf-8"))
    assert config["actions"]["representation"] == "shared_world_model_two_actor_heads"
    assert config["actions"]["tactical_actor"]["actions"] == ["WAIT", "ENTER"]
    assert config["actions"]["motion_actor"]["actions"] == ["ACCELERATE", "KEEP", "DECELERATE", "STOP"]
    assert config["actions"]["rules"]["authorized_icv_only"] is True
    assert config["actions"]["rules"]["hdv_actor_calls_allowed"] is False
    assert config["actions"]["rules"]["ungranted_icv_actor_calls_allowed"] is False
    assert config["actions"]["rules"]["wait_motion_mask"] == 0
    assert config["actions"]["alternative_if_two_heads_not_supported"]["status"] == "comparison_option_only_not_selected"
