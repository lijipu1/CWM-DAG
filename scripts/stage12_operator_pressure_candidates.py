"""Pressure-gated cooperation proposals informed only by first-round development feedback."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.control.llm_dynamic_row_synthesizer import DEFAULT,DynamicRowOperator,random_operators,LIMITS
from scripts.stage12_benchmark import EVIDENCE,write,sha
from scripts.stage11_resources import protect_worker,wait_for_memory


def main():
    protect_worker();wait_for_memory()
    queue='clip(u_feat["icv_followers"] + v_feat["icv_followers"] - 2, 0, 1)'
    overdue='clip(max(u_feat["starvation_s"], v_feat["starvation_s"]) - 5, 0, 1)'
    changes=[{'cooperative_priority_bonus':'.1 * '+queue},
             {'cooperative_priority_bonus':'.1 * '+overdue},
             {'cooperative_priority_bonus':'.1 * '+queue+' * '+overdue},
             {'cooperative_priority_bonus':'.1 * '+queue,'net_benefit_threshold_s':'.25 + .55 * '+queue},
             {'cooperative_priority_bonus':'.08 * '+queue,'net_benefit_threshold_s':'.25 + .16 * '+queue,'pair_split_preference':'.5 + .29 * '+queue},
             {'cooperative_priority_bonus':'.15 * '+queue+' * '+overdue,'net_benefit_threshold_s':'.25 + .5 * '+overdue}]
    families={'operator_pressure_candidates':[DynamicRowOperator(dict(DEFAULT,**c)) for c in changes],
              'random_pressure_candidates':random_operators(6,seed=2203)}
    for family,operators in families.items():
        folder=EVIDENCE/'models'/family;folder.mkdir(exist_ok=True);entries=[]
        for i,op in enumerate(operators):
            path=folder/f'candidate_{i}.json';assert not path.exists()
            write(path,dict(expressions=op.expressions,bounds=LIMITS,evaluated=False,selected=False,
                origin='Assistant-authored physical pressure gate' if family.startswith('operator') else 'Matched-budget random operator',
                feedback='First-round candidates with positive cooperation bonuses improved most demand tiers but regressed at 1200. Pressure gating preserves the default preference when no sustained queue is present. Official evaluation and audit outcomes were not used.'))
            entries.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
        write(folder/'registration.json',dict(candidates=entries,development_seeds=list(range(2201,2213)),
            official_evaluation_seeds_excluded=[42,73],audit_seeds_excluded=list(range(3101,3113)),round=3,
            feedback_source_sha256=sha(EVIDENCE/'operator_search_results.json')))


if __name__=='__main__':main()
