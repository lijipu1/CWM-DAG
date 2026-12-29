"""Record all development outcomes, including censored and unsafe episodes."""
from pathlib import Path
import json,csv,collections,xml.etree.ElementTree as ET,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage10_benchmark import write,EVIDENCE,OUT
out=collections.defaultdict(list)
for p in (OUT/'training').glob('*/epoch*/*/complete.json'):
 d=json.loads(p.read_text());rows=list(csv.DictReader((p.parent/'pair/controlled/vehicle_summary.csv').open()));types={r['vehicle_id']:r['vehicle_type'] for r in rows};rs=[r for r in rows if r['vehicle_type']=='ICV'];cols=list(ET.parse(p.parent/'pair/controlled/collisions.xml').iter('collision'))
 out[d['method']].append(dict(case=d['case'],epoch=p.parent.parent.name,icv_n=len(rs),time_loss_sum=sum(float(r['time_loss'] or 0) for r in rs),waiting_time_sum=sum(float(r['waiting_time'] or 0) for r in rs),icv_collisions=sum(any(types.get(c.get(k))=='ICV' for k in ['collider','victim']) for c in cols),terminated_early=d['summary'].get('training_terminated_early'),hdv_control_commands=d['summary'].get('hdv_control_command_count'),source=str(p)))
write(EVIDENCE/'development_results.json',out)
for m,rs in out.items():print(m,len(rs),round(sum(r['time_loss_sum'] for r in rs)/sum(r['icv_n'] for r in rs),4),sum(r['icv_collisions'] for r in rs),sum(r['terminated_early'] for r in rs))
