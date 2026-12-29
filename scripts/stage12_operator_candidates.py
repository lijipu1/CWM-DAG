"""Record six assistant-proposed bounded symbolic candidates before evaluation."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator,FUNCTIONS,DEFAULT,LIMITS
from scripts.stage12_benchmark import write,sha,EVIDENCE
from scripts.stage11_resources import protect_worker,wait_for_memory


def build():
    protect_worker();wait_for_memory()
    folder=EVIDENCE/'models/operator_candidates';folder.mkdir(parents=True,exist_ok=True)
    expressions=[]
    for queue,starvation,hdv in ((.25,.15,1.5),(.5,.15,1.5),(.5,.3,2.),(.75,.3,2.),(.5,.5,2.5),(.75,.5,3.)):
        expr=dict(DEFAULT)
        expr[FUNCTIONS[0]]=(f'1 + {queue} * features["icv_followers"] + {hdv} * features["hdv_followers"] '
            f'+ {starvation} * min(20, max(0, features["starvation_s"])) '
            '+ 1 / (0.1 + max(0, features["regret_slack"]))')
        expr[FUNCTIONS[1]]='0.5 + 0.15 * tanh((u_feat["starvation_s"] - v_feat["starvation_s"]) / 5)'
        expr[FUNCTIONS[2]]='0.1 * tanh((u_feat["starvation_s"] - v_feat["starvation_s"]) / 5)'
        expr[FUNCTIONS[3]]='0.25 - 0.1 * tanh((u_feat["icv_followers"] + v_feat["icv_followers"]) / 3)'
        expressions.append(expr)
    records=[]
    for i,expr in enumerate(expressions):
        operator=DynamicRowOperator(expr)
        # Exercise extremes after AST validation; all outputs must retain bounds.
        for value in (0.,1.,20.,-20.,10000.):
            feat={k:value for k in ('distance','speed','icv_followers','hdv_followers','regret_slack',
                'ncf_slack','speed_drop','arrival_shift','starvation_s')}
            values=[operator.vehicle_interference_weight(feat),operator.pair_split_preference(feat,feat,2.),
                operator.cooperative_priority_bonus(feat,feat,2.),operator.net_benefit_threshold_s(feat,feat,2.)]
            assert all(LIMITS[k][0]<=v<=LIMITS[k][1] for k,v in zip(FUNCTIONS,values))
        path=folder/f'candidate_{i}.json'
        payload=dict(expressions=expr,bounds=LIMITS,proposal=i,
            origin='Assistant-authored symbolic proposal; no external API call or measured improvement is claimed.',
            purpose='Queue and overdue weighting across the disjoint multi-demand development episodes',
            evaluated=False,selected=False)
        assert not path.exists(), 'Candidate proposals are immutable'
        write(path,payload);records.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
    write(folder/'registration.json',dict(candidates=records,development_seeds=list(range(2201,2213)),
        evaluation_seeds_excluded=[42,73],audit_seeds_excluded=list(range(3101,3113)),
        selection_metric='Per-demand paired all-vehicle time loss and waiting, conditional on all arrivals and zero ICV collisions',
        selected_operator=None,measured_gain=None))


if __name__=='__main__':build()
