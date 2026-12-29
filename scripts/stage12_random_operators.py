"""Matched six-candidate random symbolic baseline on the same development set."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage12_benchmark import EVIDENCE,write,sha
from scripts.stage11_resources import protect_worker,wait_for_memory
from src.control.llm_dynamic_row_synthesizer import random_operators


def main():
    protect_worker();wait_for_memory()
    folder=EVIDENCE/'models/random_candidates';folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,operator in enumerate(random_operators(6,seed=2201)):
        path=folder/f'candidate_{i}.json';assert not path.exists()
        write(path,dict(expressions=operator.expressions,bounds=operator.bounds,
            origin='Frozen random_operators generator',seed=2201,proposal=i,evaluated=False,selected=False))
        rows.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
    write(folder/'registration.json',dict(candidates=rows,development_seeds=list(range(2201,2213)),
        evaluated=False,simulation_budget=6*12))


if __name__=='__main__':main()
