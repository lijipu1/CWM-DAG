import json

import pytest

from src.control.joint_coordination_controller import _joint_junction_center
from src.network.runtime_geometry import load_runtime_movement_map


def fixture(tmp_path, source="/old-machine/missing.net.xml"):
    metadata = tmp_path / "map.json"
    metadata.write_text(json.dumps({"source": source, "sumo_junction_id": "82", "movements": []}))
    network = tmp_path / "active.net.xml"
    network.write_text('<net><junction id="82" x="607.16" y="313.89"/></net>')
    return metadata, network


def test_migrated_map_uses_active_network_center_without_changing_source_file(tmp_path, monkeypatch):
    metadata, network = fixture(tmp_path)
    before = metadata.read_bytes()
    monkeypatch.chdir(tmp_path.parent)
    original = json.loads(before)
    assert _joint_junction_center(original) == (0, 0)  # Historical failure mode.
    bound = load_runtime_movement_map(metadata, network, "82")
    assert _joint_junction_center(bound) == pytest.approx((607.16, 313.89))
    assert (319.79 - _joint_junction_center(bound)[1]) / 150 == pytest.approx(0.0393333333)
    assert bound["source_provenance"] == original["source"]
    assert metadata.read_bytes() == before


def test_existing_stale_source_cannot_override_the_selected_network(tmp_path):
    stale = tmp_path / "stale.net.xml"
    stale.write_text('<net><junction id="82" x="9" y="8"/></net>')
    metadata, network = fixture(tmp_path, str(stale))
    assert _joint_junction_center(load_runtime_movement_map(metadata, network, "82")) == pytest.approx((607.16, 313.89))


@pytest.mark.parametrize("failure", ["missing_network", "wrong_map_junction", "absent_network_junction", "nonfinite_center"])
def test_invalid_runtime_geometry_fails_before_model_inference(tmp_path, failure):
    metadata, network = fixture(tmp_path)
    if failure == "missing_network":
        network = tmp_path / "missing.net.xml"
    elif failure == "wrong_map_junction":
        metadata.write_text(json.dumps({"sumo_junction_id": "99"}))
    elif failure == "absent_network_junction":
        network.write_text('<net><junction id="99" x="1" y="2"/></net>')
    else:
        network.write_text('<net><junction id="82" x="nan" y="2"/></net>')
    with pytest.raises((ValueError, FileNotFoundError)):
        load_runtime_movement_map(metadata, network, "82")
