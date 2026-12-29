from itertools import combinations, permutations
from types import SimpleNamespace as NS
import random
from src.control.precedence_graph import accepted_edges
from scripts.stage11_fast_order import constrained_order


def reference(nodes,hard,soft):
    accepted=list(hard)
    constrained_order(nodes,accepted)
    for edge in soft:
        try:constrained_order(nodes,accepted+[edge])
        except ValueError:continue
        accepted.append(edge)
    return accepted


def test_every_directed_graph_on_four_vertices():
    nodes=[NS(vehicle_id=str(i)) for i in range(4)]
    edges=list(permutations([v.vehicle_id for v in nodes],2))
    for mask in range(1<<len(edges)):
        proposals=[e for i,e in enumerate(edges) if mask & (1<<i)]
        assert accepted_edges(nodes,[],proposals)==reference(nodes,[],proposals)


def test_large_random_orders_preserve_each_accepted_edge_and_order():
    rng=random.Random(1234)
    for _ in range(100):
        nodes=[NS(vehicle_id=str(i)) for i in range(40)]
        ids=[v.vehicle_id for v in nodes]
        hard=[(ids[i],ids[i+1]) for i in range(0,38,3)]
        soft=[tuple(rng.sample(ids,2)) for _ in range(120)]
        got=accepted_edges(nodes,hard,soft)
        old=reference(nodes,hard,soft)
        assert got==old
        assert constrained_order(nodes,got)==constrained_order(nodes,old)
