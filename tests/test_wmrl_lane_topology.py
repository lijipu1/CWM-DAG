from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from scripts.wmrl_audit_lane_geometry import lane_contract
from src.control.conflict_gap_controller import ConflictGapConfig
from src.control.lane_topology import LaneTopology
from src.wmrl.obs import validate_model_zones

ROOT = Path(__file__).resolve().parents[1]


def test_outgoing_lane_offsets_use_actual_connections_and_keep_legacy():
    _, geometry, _, _ = lane_contract()
    for movement, incoming, outgoing in [('E_S', '-66', '23'), ('W_S', '-23', '66'),
                                        ('N_S', '-30', '54'), ('S_S', '-54', '30')]:
        state = NS(lane_id=outgoing + '_1', movement_id=movement)
        assert geometry.connection_for(state).from_lane == incoming + '_1'
        assert geometry.topology_connection_for(state).from_lane == incoming + '_2'
        assert geometry.connection_for(state).from_lane == incoming + '_1'
        for connection in geometry.by_movement[movement]:
            for lane in connection.internal:
                state = NS(lane_id=lane, movement_id=movement)
                assert geometry.topology_connection_for(state) is connection


def test_upstream_unique_path_and_ambiguous_split_are_distinguished():
    _, geometry, _, _ = lane_contract()
    east = NS(lane_id='-25_1', movement_id='E_S')
    assert geometry.connection_for(east).from_lane == '-66_1'
    assert geometry.topology_connection_for(east).from_lane == '-66_2'
    topology = geometry._topology
    assert topology.candidates('E_S', '-25_1') == ('-66_2',)
    # A single upstream lane fans out to both straight junction paths. Its
    # future lane cannot be inferred from its current observation alone.
    assert topology.candidates('W_S', '16_0') == ('-23_1', '-23_2')
    assert topology.resolve('W_S', '16_0', '-23_1') == ('-23_1', ('-23_1', '-23_2'))
    assert topology.resolve('W_S', 'missing_lane', '-23_1') == ('-23_1', ())


def test_topology_uses_links_not_lane_numbers_and_does_not_skip_via(tmp_path):
    net = tmp_path / 'net.xml'
    net.write_text('''<net>
      <edge id="a"><lane id="a_4" length="20"/></edge>
      <edge id=":j"><lane id=":j_7" length="3"/></edge>
      <edge id="b"><lane id="b_1" length="5"/></edge>
      <edge id="c"><lane id="c_8" length="10"/></edge>
      <connection from="a" fromLane="4" to="b" toLane="1" via=":j_7"/>
      <connection from=":j" fromLane="7" to="b" toLane="1"/>
    </net>''')
    movements = {'movements': [{'movement': 'X_S', 'connection_lanes': [
        {'from_lane': 'b_1', 'to_lane': 'c_8'}]}]}
    graph = LaneTopology(net, movements)
    assert graph.candidates('X_S', 'a_4') == ('b_1',)
    assert graph.candidates('X_S', ':j_7') == ('b_1',)
    assert graph.candidates('X_S', 'c_8') == ('b_1',)
    assert LaneTopology(net, movements, max_distance_m=6).candidates('X_S', 'a_4') == ()


def test_new_replay_semantics_cannot_silently_train_or_run_legacy_model():
    assert ConflictGapConfig().connection_mapping == 'legacy_index_v1'
    assert ConflictGapConfig.from_mapping({'connection_mapping': 'topology_v1'}).connection_mapping == 'topology_v1'
    with pytest.raises(ValueError, match='connection mapping'):
        ConflictGapConfig.from_mapping({'connection_mapping': 'typo'})
    validate_model_zones({})
    validate_model_zones({'connection_mapping': 'legacy_index_v1'})
    with pytest.raises(ValueError, match='separately trained'):
        validate_model_zones({'connection_mapping': 'topology_v1'})


def test_repeat_measurement_comparison_excludes_only_output_locations():
    from scripts.wmrl_audit_connection_mapping import measured_values
    a={'measurement':{'source_file':'a/ssm.xml','collisions':0,'error':1.0}}
    b={'measurement':{'source_file':'b/ssm.xml','collisions':0,'error':1.0}}
    assert measured_values(a)==measured_values(b)
    b['measurement']['error']+=1e-12
    assert measured_values(a)!=measured_values(b)
