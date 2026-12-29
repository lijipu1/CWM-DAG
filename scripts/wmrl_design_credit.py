#!/usr/bin/env python3
"""Design-time LLM reasoning over measured per-vehicle causal forks.

The same validated FiLM function parameters are used in training and execution.
Actor anchors are simulator-verified interventions, never invented LLM actions.
No online LLM calls, distillation, or changes to safety/acceptance thresholds.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.control.llm_client import chat_json
from src.wmrl import graph as G, fork_credit as C

BOUNDS=dict(near_weight=(0.,2.),overdue_weight=(0.,2.),teacher_weight=(.005,.1),tail_weight=(1.,3.),hdv_weight=(1.,3.))


def validate(parameters):
    if not isinstance(parameters,dict) or set(parameters)!=set(BOUNDS)|{'modulator_weights'}:
        raise ValueError('Require exactly five credit weights and the six-field modulator')
    clean={}
    for k,(lo,hi) in BOUNDS.items():
        v=parameters[k]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not lo<=v<=hi:
            raise ValueError(f'Invalid credit field: {k}')
        clean[k]=float(v)
    clean['modulator_weights']=G.validate_modulator(parameters['modulator_weights'])
    return clean


def manual_parameters():
    return dict(near_weight=0.,overdue_weight=0.,teacher_weight=.02,tail_weight=1.,hdv_weight=1.,
                modulator_weights=G.validate_modulator())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fork-data',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--interval',type=float,default=.4)
    ap.add_argument('--endpoint',default='http://127.0.0.1:8849/v1/chat/completions')
    ap.add_argument('--model',default='qwen3-32b-gptq')
    ap.add_argument('--controls-only',action='store_true',help='Explicit manual/random ablations; no fake LLM result')
    a=ap.parse_args()
    if a.output.exists() and any(a.output.iterdir()): raise FileExistsError('Preserve frozen proposals; use a new output')
    a.output.mkdir(parents=True,exist_ok=True)
    all_cases=C.cases(a.fork_data,C.TRAIN,a.interval)
    if not all_cases: raise ValueError('No verified training forks')
    cards=C.select_cards(all_cases)
    winners={c['case_id']:1. for c in cards if c['verified_window_win']}
    # Retain the complete numeric evidence separately from the bounded prompt.
    (a.output/'all_cards.json').write_text(json.dumps([c['card'] for c in all_cases],indent=2)+'\n')
    schema=dict(parameters={**{k:f'ONE number in [{v[0]}, {v[1]}]' for k,v in BOUNDS.items()},'modulator_weights':{k:f'ONE number in [{v[0]}, {v[1]}]' for k,v in G.MOD_BOUNDS.items()}},
                anchor_weights={k:'finite confidence weight in [0,2]' for k in winners},
                rationale={c['case_id']:'One short causal explanation citing the observed state/effect; do not infer final return.' for c in cards})
    summary=[]
    for option in sorted({c['card']['option'] for c in all_cases}):
        group=[c['card'] for c in all_cases if c['card']['option']==option]
        summary.append(dict(option=option,cases=len(group),wins=sum(c['verified_window_win'] for c in group),
                            unchanged=sum(abs(c['total_time_loss_effect'])<=.001 for c in group)))
    def compact(value):
        if isinstance(value,float): return round(value,4)
        if isinstance(value,dict): return {k:compact(v) for k,v in value.items()}
        if isinstance(value,list): return [compact(v) for v in value]
        return value
    prompt='''Analyze these verified, paired counterfactual branches from TRAINING seeds only.
A per-vehicle graph RSSM uses real movement-conflict, statutory-yield, and physical lane-following graphs.
A continuous actor outputs priority [-1,1], signed timing [-.8,+2.4] seconds, and hand-back/veto.
The action clock is INTERVAL seconds. Three per-vehicle critics use complete paired outcomes.
Your function has four FiLM channels: kinetic asymmetry against conflicting controlled ICVs;
trailing HDV pressure on the same lane; NCF urgency from online predictions; HDV window proximity.
A bounded physical clearance potential uses gamma*Phi(next)-Phi(current). It does not certify safety.
Each parameter must be ONE scalar number, never an interval or a list.
Adjust its six function parameters and five credit weights using the detailed cluster states and
per-vehicle branch effects, explaining winners and tail failures. Return the exact schema below.
You may weight ONLY the listed verified winning branch IDs, each in [0,2]. The measured actions
and outcomes are immutable. They supply a small KL anchor on the actor in addition to pathwise
imagination. Never invent actions or labels, infer a final paired benefit from a finite-window gain,
or claim HDV/safety/final-tail acceptance. Statutory HDV windows, certificates, physical acceleration
limits, unchanged acceptance gates, and complete vehicle accounting remain in force.
near_weight weights distance<45m; overdue_weight weights clipped NCF_overdue/10s in [0,1.5];
combined auxiliary sample weight is clipped to [1,4]. teacher_weight regularizes N(0,1) in latent
action coordinates; tail/HDV weights initialize bounded Lagrange multipliers. No runtime LLM.
Return ONLY JSON.\nSCHEMA:\n'''.replace('INTERVAL',str(a.interval))+json.dumps(schema)+'\nCOVERAGE:\n'+json.dumps(summary)+'\nCASES:\n'+json.dumps(compact(cards),separators=(',',':'))
    (a.output/'prompt.txt').write_text(prompt)
    rng=np.random.default_rng(7341)
    random={k:float(rng.uniform(lo,hi)) for k,(lo,hi) in BOUNDS.items()}
    random['modulator_weights']={k:float(rng.uniform(lo,hi)) for k,(lo,hi) in G.MOD_BOUNDS.items()}
    proposals=[('manual',manual_parameters(),winners),('random',random,{k:float(rng.uniform(0,2)) for k in winners})]
    response=None
    if not a.controls_only:
        def obj(properties):
            return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)
        def bounded(bounds): return {k:dict(type='number',minimum=lo,maximum=hi) for k,(lo,hi) in bounds.items()}
        output_schema=obj(dict(parameters=obj({**bounded(BOUNDS),'modulator_weights':obj(bounded(G.MOD_BOUNDS))}),
            anchor_weights=obj({k:dict(type='number',minimum=0,maximum=2) for k in winners}),
            rationale=obj({c['case_id']:dict(type='string') for c in cards})))
        (a.output/'response_schema.json').write_text(json.dumps(output_schema,indent=2)+'\n')
        response=chat_json(endpoint=a.endpoint,model=a.model,prompt=prompt,timeout_s=180,seed=7341,max_tokens=4000,
            extra_body={'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_schema','json_schema':{'name':'causal_design','strict':True,'schema':output_schema}}})
        (a.output/'raw_response.json').write_text(json.dumps(response,ensure_ascii=False,indent=2)+'\n')
        proposals.append(('llm',validate(response.get('parameters')),C.validate_anchor_weights(response.get('anchor_weights'),cards)))
    for name,parameters,weights in proposals:
        artifact=dict(parameters=validate(parameters),anchor_weights=C.validate_anchor_weights(weights,cards),source=name,
            training_cards=cards,fork_sources=list(map(str,a.fork_data)),action_interval_s=a.interval,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),efficacy_established=False,
            rationale=response.get('rationale') if name=='llm' else 'Frozen ablation control')
        (a.output/f'{name}.json').write_text(json.dumps(artifact,indent=2)+'\n')
    print(json.dumps(dict(cards=len(cards),verified_wins=len(winners),proposals=[p[0] for p in proposals])),flush=True)


if __name__=='__main__': main()
