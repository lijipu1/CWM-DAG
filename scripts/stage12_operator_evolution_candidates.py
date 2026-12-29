"""Second disjoint round isolates pressure-activated changes after round-one feedback."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,write,sha
from scripts.stage11_resources import protect_worker,wait_for_memory
from src.control.llm_dynamic_row_synthesizer import DEFAULT,DynamicRowOperator,random_operators,LIMITS


def main():
    protect_worker();wait_for_memory()
    # Only physical queue and overdue features enter the expressions.
    gate='clip(max(u_feat["starvation_s"], v_feat["starvation_s"]) - 5, 0, 1)'
    queue='clip(u_feat["icv_followers"] + v_feat["icv_followers"] - 2, 0, 1)'
    differences=[
        {'net_benefit_threshold_s':'0.25 - 0.15 * '+gate},
        {'net_benefit_threshold_s':'0.25 + 0.5 * '+gate},
        {'pair_split_preference':'0.5 + 0.15 * '+queue+' * tanh((u_feat["starvation_s"] - v_feat["starvation_s"]) / 5)'},
        {'pair_split_preference':'0.5 - 0.15 * '+queue+' * tanh((u_feat["starvation_s"] - v_feat["starvation_s"]) / 5)'},
        {'vehicle_interference_weight':DEFAULT['vehicle_interference_weight']+' + 0.25 * max(0, features["starvation_s"] - 5)'},
        {'net_benefit_threshold_s':'0.25 + 0.25 * tanh((u_feat["hdv_followers"] + v_feat["hdv_followers"]) / 3)'}]
    families={'operator_evolution_candidates':[DynamicRowOperator(dict(DEFAULT,**change)) for change in differences],
              'random_evolution_candidates':random_operators(6,seed=2202)}
    for family,operators in families.items():
        folder=EVIDENCE/'models'/family;folder.mkdir(exist_ok=True);entries=[]
        for i,operator in enumerate(operators):
            path=folder/f'candidate_{i}.json';assert not path.exists()
            write(path,dict(expressions=operator.expressions,bounds=LIMITS,evaluated=False,selected=False,
                origin='Assistant-authored pressure-gated mutation' if family.startswith('operator') else 'Matched-budget random operator',
                feedback='Round one changed several functions together and showed small low-flow regressions. This round isolates one physical effect per candidate. No official evaluation outcomes used.'))
            entries.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
        write(folder/'registration.json',dict(candidates=entries,development_seeds=list(range(2201,2213)),
            official_evaluation_seeds_excluded=[42,73],audit_seeds_excluded=list(range(3101,3113)),round=2))


if __name__=='__main__':main()
