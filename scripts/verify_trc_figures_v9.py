"""Independent vector, typography, files, and recorded Shapely layout QA."""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage13_common import environment,memory_gate,sha,write,EVIDENCE,OUT

def verify_data(record):
 from scripts.build_trc_figures_v9 import SOURCE,DATA,rows,peak_source
 import numpy as np
 from scripts.stage13_measurements import read_rows
 number=record['number'];payload=record.get('payload',{})
 if 'carry_forward' in record:
  carried=record['carry_forward'];assert sha(carried['source'])==carried['sha256']
  assert sha(SOURCE/'stage12_evidence/figures_v8/manifest.json')==carried['qa_manifest_sha256']
  return
 assert record['historical_master_sha256']==sha(SOURCE/'stage12_evidence/trc_stage12_master_results.json')
 if number==2:assert payload['nominal_coverage']==DATA['protocol']['nominal_coverage']
 if number==3:assert payload['burst_defaults']==DATA['protocol']['compatible_burst_defaults']
 if number in (5,6,10):
  manifest=SOURCE/'stage12_evidence/figures_v8/manifest.json';original=json.loads(manifest.read_text())['numeric_payload']
  if number==5:assert payload==original['fig5']
  if number==6:
   assert payload['source_manifest_sha256']==sha(manifest)
   assert payload['tiers']==original['fig6/tiers']
   for key,values in payload['curves'].items():assert values==original[key]
  if number==10:
   assert payload['source_manifest_sha256']==sha(manifest)
   assert payload['frozen_trajectory_payload']==original['fig9']
 if number==7:
  from scripts.build_trc_figures_v9 import pooled,SOTA
  source=EVIDENCE/'canonical_smoothness_fuel.json';assert payload['source_sha256']==sha(source)
  data=json.loads(source.read_text())['by_condition']['canonical']['methods']
  assert set(payload['values'])==set(SOTA)
  for method,values in payload['values'].items():
   rows_=DATA['scenarios'][method]
   assert values['waiting']==pooled(method,'waiting_time')
   assert values['rolling']==100*sum(r['rolling_count'] for r in rows_)/sum(r['rolling_denominator'] for r in rows_)
   for key,value in data[method]['sum_counts'].items():assert values[key]==value
 if number==8:
  for p in (.8,1.):
   for method in ('Signal-Control','Max-Pressure','CGC-Statutory','CWM-DAG'):
    samples=[rows(peak_source(method,p,s)/'vehicle_summary.csv') for s in (42,73)]
    expected=dict(waiting=float(np.mean([np.mean([float(r['waiting_time'] or 0) for r in s]) for s in samples])),
       time_loss=float(np.mean([np.mean([float(r['time_loss'] or 0) for r in s]) for s in samples])),
       throughput=float(np.mean([6*sum(60<=float(r['arrival'] or -1)<660 for r in s) for s in samples])))
    assert payload['values'][f'{p}/{method}']==expected
 if number==9:
  from scripts.stage12_figure_geometry import network
  center=network()['center'];proofs=payload['vehicle_proofs'];assert payload['network_sha256']==sha(ROOT/'data/sumo/chongqing_full.net.xml')
  for method,info in payload['methods'].items():
   path=Path(info['source_trajectory_path']);assert sha(path)==info['source_trajectory_sha256']
   data=read_rows(Path(str(path).removesuffix('.gz')))
   frame=[r for r in data if abs(float(r['simulation_time'])-payload['frame_time_s'])<1e-6
       and -70<=float(r['x'])-center[0]<=70 and -65<=float(r['y'])-center[1]<=65]
   assert len(frame)==info['visible_vehicles'];assert sum(float(r['speed'])<=2 for r in frame)==info['queued']
   assert sum(r['inside_target_junction']=='True' for r in frame)==info['in_box']
   assert abs(np.mean([float(r['speed']) for r in frame])-info['mean_speed_mps'])<1e-12
   summary=read_rows(info['source_summary_path']);assert abs(np.mean([float(r['waiting_time'] or 0) for r in summary])-info['episode_wait_s'])<1e-12
   selected=[v for v in proofs if v['method']==method];lookup={r['vehicle_id']:r for r in frame}
   assert {v['vehicle_id'] for v in selected}==set(lookup)
   for v in selected:
    raw=lookup[v['vehicle_id']];assert v['vehicle_type']==raw['vehicle_type'] and v['speed']==float(raw['speed'])
    assert np.allclose(v['front'],[float(raw['x'])-center[0],float(raw['y'])-center[1]],rtol=0,atol=1e-12)
    assert abs(np.linalg.norm(v['heading_unit'])-1)<1e-10
 if number==11:
  assert payload['training']=={m:DATA['training'][m] for m in ('PPO','MAPPO','SAC')}
  coverage=DATA['conformal_audit']['pooled_vehicle_coverage']
  for key,shown in payload['coverage'].items():
   source=coverage[key];values=[100*r['empirical_coverage'] for q,r in source.items() if q!='Overall' and int(q)>=2000 and r['empirical_coverage'] is not None]
   assert shown==dict(pooled=100*source['Overall']['empirical_coverage'],minimum=min(values),maximum=max(values))
  candidates=[];eligible=[];best=[];incumbent=None
  baseline=float(np.mean([r['time_loss'] for r in DATA['operator_search'][0]['per_demand']['analytical'].values()]))
  for search in DATA['operator_search']:
   reference=search['per_demand']['analytical']
   for i in range(6):
    row=search['per_demand'].get(str(i));valid=bool(row and search['valid'][str(i)])
    value=float(np.mean([r['time_loss'] for r in row.values()])) if valid else None
    accept=valid and all(row[q][k]<=reference[q][k]+1e-10 for q in reference for k in ('waiting_time','time_loss'))
    candidates.append(value);eligible.append(accept)
    if accept:incumbent=value if incumbent is None else min(value,incumbent)
    best.append(incumbent)
  assert payload['candidates']==candidates and payload['eligible']==eligible and payload['best']==best
  assert payload['baseline']==baseline and payload['delta']==baseline-best[-1]
 if number==13:assert payload['source_sha256']==sha(EVIDENCE/'ablation_v0_v6_results.json')
 if number==15:
  for name,digest in payload['sources'].items():assert sha(EVIDENCE/name)==digest

def verify(partial=False):
 from scripts.build_trc_figures_v9 import NAMES,FIG,QA,WIDTH_PT
 import pymupdf as fitz
 from PIL import Image
 from shapely.geometry import box
 environment();memory_gate();errors=[];reports={};missing=[]
 for name in NAMES:
  paths=[FIG/(name+'.'+ext) for ext in ('pdf','png')];auditfile=QA/(name+'.json')
  if not all(p.exists() for p in paths+[auditfile]):missing.append(name);continue
  record=json.loads(auditfile.read_text());layout=record['layout']
  try:verify_data(record)
  except Exception as e:errors.append([name,'empirical source verification',repr(e)])
  for p in paths:
   if sha(p)!=record['outputs'][p.name]:errors.append([name,'output hash mismatch',p.name])
  if layout['text_collisions']:errors.append([name,'text intersections',layout['text_collisions']])
  if layout['errors']:errors.append([name,'layout errors',layout['errors']])
  if record['minimum_print_font_pt']<8.5:errors.append([name,'print font too small'])
  doc=fitz.open(paths[0]);page=doc[0]
  if len(doc)!=1 or abs(page.rect.width-WIDTH_PT)>.01:errors.append([name,'page size'])
  spans=[s for block in page.get_text('dict')['blocks'] if block['type']==0 for line in block['lines'] for s in line['spans']]
  span_intersections=[]
  for i,a in enumerate(spans):
   if not a['text'].strip():continue
   for b in spans[i+1:]:
    if b['text'].strip() and box(*a['bbox']).intersection(box(*b['bbox'])).area>1e-9:
     span_intersections.append([a['text'],b['text']])
  if span_intersections:errors.append([name,'independent PDF text intersections',span_intersections])
  if not spans or any(s['color']!=0 for s in spans):errors.append([name,'text not pure black'])
  if any(s['size']<8.49 for s in spans):errors.append([name,'PDF font size'])
  fonts=page.get_fonts(full=True)
  if any('TimesNewRoman' not in f[3].replace('-','') and 'DejaVuSerif' not in f[3].replace('-','') for f in fonts):errors.append([name,'font family'])
  if any(not doc.extract_font(f[0])[3] for f in fonts):errors.append([name,'unembedded font'])
  forbidden=[w for w in ('h-cpdag','gpu','cuda','vmap','v235','v348') if w in page.get_text().lower()]
  if forbidden:errors.append([name,'forbidden text',forbidden])
  if page.get_images():errors.append([name,'raster in PDF'])
  with Image.open(paths[1]) as image:
   if any(abs(d-300)>.02 for d in image.info.get('dpi',(0,0))):errors.append([name,'PNG DPI'])
   if abs(image.width-page.rect.width/72*300)>1.1:errors.append([name,'PNG width'])
  render=OUT/'figure_qa/pdf_render';render.mkdir(parents=True,exist_ok=True)
  page.get_pixmap(dpi=120,alpha=False).save(render/(name+'.png'))
  reports[name]=dict(pdf_sha256=sha(paths[0]),png_sha256=sha(paths[1]),
      layout_sha256=sha(auditfile),all_text_black=all(s['color']==0 for s in spans),
      min_pdf_font_pt=min(s['size'] for s in spans),native_vector=not bool(page.get_images()),
      text_intersections=len(layout['text_collisions']),pdf_text_intersections=len(span_intersections),layout_errors=len(layout['errors']))
  doc.close()
 result=dict(passed=not errors and (partial or not missing),complete=not missing,
     required_figures=15,observed_figures=len(reports),missing=missing,errors=errors,outputs=reports,
     verifier_sha256=sha(__file__),layout_scope='Shapely rendered text boxes against every text box and plotted marker, plus independent pairwise PDF text-span bounding-box intersections. Carried vector marker geometry inherits the original audit under uniform scaling.')
 if result['passed'] and result['complete'] and not partial:
  import shutil
  destination=EVIDENCE/'figures_v9';destination.mkdir(exist_ok=True)
  archived={}
  for name in reports:
   source=QA/(name+'.json');target=destination/(name+'.json')
   shutil.copyfile(source,target);assert sha(target)==reports[name]['layout_sha256']
   archived[str(target.relative_to(ROOT))]=sha(target)
  result['archived_layout_records']=archived
 write(EVIDENCE/('figures_v9_partial_verification.json' if partial else 'figures_v9_verification.json'),result)
 print(json.dumps({k:v for k,v in result.items() if k!='outputs'},indent=2))
 return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args()
 result=verify(a.partial);sys.exit(0 if result['passed'] else 1)
