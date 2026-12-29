"""Repair a declared-but-unconnected incoming lane; rerun all T-topology cases."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *

def main():
    environment();protect_inputs()
    with admission():
        from scripts.stage13_topology import generate,signal_plans,phase_metadata
        from scripts.stage13_geometry_adapter import verify
        archive=OUT/'topology_lane_connectivity_revision';archive.mkdir(exist_ok=True)
        for relative in ('topologies/Topo-B','frozen_routes/Topo-B'):
            old=OUT/relative;new=archive/relative
            if old.exists() and not new.exists():new.parent.mkdir(parents=True,exist_ok=True);old.rename(new)
        generate('Topo-B');signal_plans('Topo-B');phase_metadata('Topo-B');verify('Topo-B')
        verify('Topo-A')
        from src.wmrl.graph import geometry_contract
        original=geometry_contract();contracts={}
        for name in ('Topo-A','Topo-B'):
            mmap=json.loads((OUT/'topologies'/name/'data/metadata/movement_map.json').read_text());lanes={}
            for movement in mmap['movements']:
                for connection in movement['connection_lanes']:lanes.setdefault(connection['from_lane'],set()).add(movement['movement'])
            contracts[name]=dict(physical_lane_count=len(lanes),unrecognized_physical_lanes=sorted(set(lanes)-set(original['lane_names'])),
                multi_movement_physical_lanes={k:sorted(v) for k,v in lanes.items() if len(v)>1})
        write(EVIDENCE/'topology_ranker_contract_audit.json',dict(original_physical_lanes=list(original['lane_names']),new_topologies=contracts,
            exact_crn_transfer_verified=False,structural_symbolic_transfer_evaluated=True,weights_retrained=False,
            reason='Frozen ranker requires original physical-lane indices and one movement per physical lane; geometric relabeling alone does not preserve its learned birth/path semantics.',
            source_sha256={f:sha(ROOT/f) for f in ('src/wmrl/graph.py','src/wmrl/counterfactual_passby_scorer.py')}))
        write(EVIDENCE/'topology_lane_connectivity_revision.json',dict(complete=True,
            reason='West incoming lane 2 had no feasible movement in the initial T network. Repair to right-only lane 0 and through lanes 1/2, consistent with the specified three usable arterial lanes.',
            archive=str(archive.relative_to(ROOT)),all_75_prior_topology_b_episodes_invalidated=True,
            replacement_episode_count_required=75,network_rebuild_complete=True,
            signal_plan_revision='Webster critical demand computed from feasible turn-to-lane allocation. In the T intersection, the dedicated arterial turn lane carries half the approach demand; averaging demand over three lanes understates the critical ratio.',
            topology_a_unchanged=True,outcome_based_geometry_selection=False,
            new_network_sha256=sha(OUT/'topologies/Topo-B/Topo-B.net.xml'),new_signal_network_sha256=sha(OUT/'topologies/Topo-B/Topo-B_signal.net.xml'),
            frozen_signal_plans_sha256=sha(OUT/'topologies/Topo-B/signal_plans.json')))

if __name__=='__main__':main()
