"""Retain the prior pair where complete; otherwise select a fully observed pair."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage10_benchmark import EVIDENCE,source_pair,write,sha
methods=['NonCoop-Rule','VTL-Phase','VP-DFST','Ours'];case=(1400,1.,42)
previous=json.loads((ROOT/'stage9_evidence/figure3_selection.json').read_text())
records={m:json.loads((EVIDENCE/'metrics/f1400_p1_s42'/(m+'.json')).read_text()) for m in methods}
lookup={m:{tuple(p['key']):p for p in r['passages']} for m,r in records.items()}
opps=json.loads((source_pair(case)/'controlled/runtime/passby_passages.json').read_text())['opportunities']
def measure(opp):
 u,v,a,b,i=opp;result={}
 for m in methods:
  pair=[lookup[m].get((u,a,b,i)),lookup[m].get((v,b,a,i))]
  if any(p is None or not p['entered'] or not p['cleared'] or p['begin'] is None or p['end'] is None for p in pair):return None
  result[m]=pair
 return result
pair=previous['opportunity'];evidence=measure(pair)
rule='Retain the pre-existing Stage 9 vehicle pair; expand the common physical-time window to include every Stage 10 swept passage.'
if evidence is None:
 choices=[]
 for opp in opps:
  ev=measure(opp)
  if ev is None or min(p['minimum_speed_mps'] for p in ev['Ours'])<3:continue
  gap=max(p['begin'] for p in ev['Ours'])-min(p['end'] for p in ev['Ours'])
  if gap<0:continue
  lo=min(p['begin'] for ps in ev.values() for p in ps);hi=max(p['end'] for ps in ev.values() for p in ps)
  choices.append(((hi-lo,lo),opp,ev))
 if not choices:raise RuntimeError('No common fully observed rolling pair')
 _,pair,evidence=min(choices,key=lambda x:x[0]);rule='Prior pair incomplete. Among common fully observed pairs with Ours swept speeds >=3 m/s and nonnegative swept gap, minimize shared span then earliest passage. Illustration only.'
lo=min(p['begin'] for ps in evidence.values() for p in ps);hi=max(p['end'] for ps in evidence.values() for p in ps)
write(EVIDENCE/'figure3_selection.json',dict(case=case,opportunity=pair,selection_rule=rule,window=[round(max(0,lo-6),1),round(hi+6,1)],evidence=evidence,source_metrics_sha256={m:sha(EVIDENCE/'metrics/f1400_p1_s42'/(m+'.json')) for m in methods}))
