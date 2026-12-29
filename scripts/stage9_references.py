"""Retrieve publisher-deposited Crossref metadata; preserve every response for review."""
import requests,json,time,concurrent.futures,difflib,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'stage9_evidence/references';OUT.mkdir(exist_ok=True)
QUERIES={
'dresner2008':'A Multiagent Approach to Autonomous Intersection Management',
'ferreira2010':'Self-organized traffic control',
'riostorres2017':'A Survey on the Coordination of Connected and Automated Vehicles at Intersections and Merging at Highway On-Ramps',
'levin2017':'Conflict-point formulation of intersection control for autonomous vehicles',
'xu2018':'Distributed conflict-free cooperation for multiple connected vehicles at unsignalized intersections',
'mirheli2018':'Development of a signal-head-free intersection control logic in a fully connected and autonomous vehicle environment',
'mirheli2019':'A consensus-based distributed trajectory control in a signal-free intersection',
'malikopoulos2018':'A decentralized optimal control framework for connected automated vehicles at urban intersections',
'lee2012':'Development and evaluation of a cooperative vehicle intersection control algorithm under the connected vehicles environment',
'fajardo2011':'Automated Intersection Control Performance of Future Innovation Versus Current Traffic Signal Control',
'zohdy2016':'Intersection management via vehicle connectivity: The intersection cooperative adaptive cruise control system concept',
'talebpour2016':'Influence of connected and autonomous vehicles on traffic flow stability and throughput',
'tachet2016':'Revisiting street intersections using slot-based systems',
'levinboyles2016':'A multiclass cell transmission model for shared human and autonomous vehicle roads',
'li2014':'A Survey of Autonomous Driving: Common Practices and Emerging Technologies',
'dresner2004':'Multiagent traffic management: a reservation-based intersection control mechanism',
'colombo2014':'Least restrictive supervisors for intersection collision avoidance: A scheduling approach',
'ame s2017'.replace(' ',''):'Control Barrier Function Based Quadratic Programs for Safety Critical Systems',
'alshiekh2018':'Safe Reinforcement Learning via Shielding',
'mnih2015':'Human-level control through deep reinforcement learning',
'schulman2015':'Trust Region Policy Optimization',
'haarnoja2018':'Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor',
'yu2022':'The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games',
'lowe2017':'Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments',
'rashid2018':'QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning',
'foerster2018':'Counterfactual Multi-Agent Policy Gradients',
'iqbal2019':'Actor-Attention-Critic for Multi-Agent Reinforcement Learning',
'hafner2019':'Learning Latent Dynamics for Planning from Pixels',
'hafner2025':'Mastering diverse control tasks through world models',
'romera2024':'Mathematical discoveries from program search with large language models',
'angelopoulos2023':'A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification',
'romano2019':'Conformalized Quantile Regression',
'lei2018':'Distribution-Free Predictive Inference for Regression',
'barber2023':'Conformal prediction beyond exchangeability',
'lopez2018':'Microscopic Traffic Simulation using SUMO',
'treiber2000':'Congested traffic states in empirical observations and microscopic simulations',
'krauss1997':'Metastable states in a microscopic model of traffic flow',
'get tman2008'.replace(' ',''):'Surrogate Safety Assessment Model and Validation',
'wilcoxon1945':'Individual Comparisons by Ranking Methods',
'holm1979':'A Simple Sequentially Rejective Multiple Test Procedure',
'glasserman1992':'Some Guidelines and Guarantees for Common Random Numbers',
'stern2018':'Dissipation of stop-and-go waves via control of autonomous vehicles: Field experiments',
'kesting2008':'Adaptive cruise control design for active congestion avoidance',
'w u2022'.replace(' ',''):'Flow: A Modular Learning Framework for Mixed Autonomy Traffic',
}

def norm(t):return re.sub(r'[^a-z0-9]','',t.lower())
def get(k,title):
    path=OUT/(k+'.json')
    if path.exists():return
    for attempt in range(4):
        try:
            r=requests.get('https://api.crossref.org/works',params={'query.title':title,'rows':5},timeout=45);r.raise_for_status()
            items=r.json()['message']['items'];best=max(items,key=lambda v:difflib.SequenceMatcher(None,norm(title),norm(v.get('title',[''])[0])).ratio())
            score=difflib.SequenceMatcher(None,norm(title),norm(best.get('title',[''])[0])).ratio()
            path.write_text(json.dumps(dict(query=title,match_score=score,source=r.url,retrieved_at=time.time(),metadata=best),indent=2))
            print(k,round(score,3),best.get('title'),best.get('DOI'),flush=True);return
        except Exception as e:
            if attempt==3:print(k,repr(e),flush=True)
            time.sleep(1)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(lambda kv:get(*kv),QUERIES.items()))
