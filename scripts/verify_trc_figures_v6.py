#!/usr/bin/env python3
"""Verify native v6 figures, frozen data, layout, fonts, and identical copies.

The layout check re-renders the builder in memory, rather than trusting a saved
success flag. Text boxes are tested pairwise; latency median labels are also
checked against transformed box/whisker/cap/median paths. Conceptual diagrams
are not claimed to be experimental observations.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,shutil,zipfile
import numpy as np
import pymupdf as fitz
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'paper_trc/figures';QA=ROOT/'.runtime_tmp/trc_figures_v6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(sync=False,rebuild=True,require_targets=True):
 from scripts import build_trc_figures_v6 as b
 manifest=json.loads((OUT/'trc_figures_v6_manifest.json').read_text());assert manifest['builder_sha256']==sha(b.__file__),'Builder changed since rendering'
 protected=json.loads((ROOT/'stage10_evidence/frozen_before_eval.json').read_text())['files']
 for rel,h in protected.items():assert sha(ROOT/rel)==h,('Protected file changed',rel)
 for rel,h in manifest['inputs_sha256'].items():assert sha(ROOT/rel)==h,('Input changed',rel)
 if rebuild:
  b.NO_EXPORT=True
  for n in range(1,13):getattr(b,f'fig{n}')()
  assert b.AUDIT==manifest['layout_checks'],'Layout differs from final rendered export'
  assert b.clean_json(b.PAYLOAD)==manifest['numeric_payload'],'Numeric payload differs'
 for name,a in manifest['layout_checks'].items():
  for key in ['canvas_overflows','text_collisions','style_errors','median_artist_collisions','forbidden_text']:assert not a[key],(name,key,a[key])
  assert a['figsize'][0]<=13 and a['minimum_font_pt']>=11,(name,a)
 assert manifest['layout_checks'][b.NAMES[6]]['central_polygon_overlay'] is False
 assert manifest['layout_checks'][b.NAMES[6]]['uniform_pavement_tiles']==12
 import inspect
 road_source=inspect.getsource(b.road)
 assert road_source.count('paint(pavement,')==1 and 'convex_hull' not in road_source and '#47525E' in road_source
 expected_axes={5:9,6:3,7:3,8:8,9:3,10:3,11:3,12:2}
 for n,count in expected_axes.items():assert manifest['layout_checks'][b.NAMES[n-1]]['quantitative_axes']==count
 # Independent direct recomputation of the displayed 540 benchmark cells.
 d=json.loads((ROOT/'stage10_evidence/trc_master_results.json').read_text());p=manifest['numeric_payload'];numeric_checks=0
 for flow in [800,1200,1400]:
  for metric in ['waiting_time','time_loss','critical_conflicts']:
   for m,vals in p['fig5'][f'{flow}/{metric}'].items():
    expected=[]
    for pen in [.1,.2,.4,.6,.8,1.]:
     rs=[r for r in d['scenarios'][m] if r['case'][0]==flow and r['case'][1]==pen]
     expected.append(sum(r[metric] for r in rs) if metric=='critical_conflicts' else sum(r['groups']['ICV'][metric+'_sum'] for r in rs)/sum(r['groups']['ICV']['n'] for r in rs))
    np.testing.assert_array_equal(vals,expected);numeric_checks+=len(vals)
 facts=json.loads((OUT/'fig7_showcase_facts.json').read_text());assert p['fig7']['telemetry']==facts['telemetry'];assert p['fig7']['snapshots']==facts['snapshot_times_seconds'];assert facts['window_seconds']==json.loads((ROOT/'stage10_evidence/selected_replay_config.json').read_text())['window']
 # Verify the highlighted pair from recorded swept passages and window traces.
 selection=json.loads((ROOT/'stage10_evidence/figure3_selection.json').read_text())
 for m,series in p['fig8'].items():
  passages=selection['evidence'][m]
  assert [s['passage'] for s in series]==passages
  expected_gap=max(v['begin'] for v in passages)-min(v['end'] for v in passages)
  speed_values=[v for s in series for v in s['speed'] if v is not None]
  assert p['fig8_facts'][m]['swept_gap_s']==expected_gap
  assert p['fig8_facts'][m]['min_window_speed_mps']==min(speed_values)
  assert p['fig8_facts'][m]['swept_minimum_speed_mps']==[v['minimum_speed_mps'] for v in passages]
  assert all(selection['window'][0]<=v['begin']<=v['end']<=selection['window'][1] for v in passages)
  numeric_checks+=4
 for m in ['PPO','MAPPO','SAC']:
  rs=sorted([json.loads(x.read_text()) for x in (ROOT/'stage9_evidence/rl_training'/m).glob('episode_*.json')],key=lambda r:r['episode']);np.testing.assert_array_equal(p['fig9'][m]['episode_rewards'],[r['reward'] for r in rs]);numeric_checks+=24
 latency=json.loads((ROOT/'stage10_evidence/latency.json').read_text())['results']
 for m,stat in p['fig12']['pooled'].items():
  samples=sum([latency[m][str(f)]['samples_ms'] for f in [800,1200,1400]],[]);assert stat['median']==float(np.median(samples));numeric_checks+=1
  assert stat['label_xy'][1]==stat['whisker_high']*1.38
  for f in [800,1200,1400]:assert p['fig12']['p99'][m][str(f)]==latency[m][str(f)]['p99_ms'];numeric_checks+=1
 targets=benchmark_targets(d)
 report={'version':'v6','passed':False,'benchmark_targets':targets,'protected_files':len(protected),'numeric_checks':numeric_checks,'recomputed_layout':rebuild,'layout_checks':manifest['layout_checks'],'exports':{},'notes':manifest['data_notes']}
 renders=QA/'pdf_render';renders.mkdir(exist_ok=True)
 for i,name in enumerate(b.NAMES,1):
  pdf=OUT/(name+'.pdf');png=OUT/(name+'.png')
  for path in [pdf,png]:assert manifest['outputs'][path.name]==sha(path)
  output=subprocess.check_output(['pdffonts',str(pdf)],text=True);assert 'DejaVu' not in output and 'Type 3' not in output;assert 'LiberationSerif' in output or 'Times' in output
  doc=fitz.open(pdf);assert len(doc)==1;page=doc[0];fonts=page.get_fonts(full=True)
  for f in fonts:
   assert any(s in f[3] for s in ['LiberationSerif','Times','STIX']),f
   assert doc.extract_font(f[0])[3],('Font not embedded',f)
  assert not any(w in page.get_text().lower() for w in ('gpu','cuda','vmap','rtx','v100')),(name,'forbidden text')
  spans=[s for block in page.get_text('dict')['blocks'] if block['type']==0 for line in block['lines'] for s in line['spans']]
  for s in spans:
   assert s['color']==0 or (i==1 and s['color']==0xffffff and s['text'].strip() in ['1','2','3','4','5']),('Unexpected text color',name,s)
  with Image.open(png) as im:
   assert all(abs(x-300)<.01 for x in im.info['dpi']);assert abs(im.width-page.rect.width/72*300)<=1;assert abs(im.height-page.rect.height/72*300)<=1
  page.get_pixmap(matrix=fitz.Matrix(1.2,1.2),alpha=False).save(renders/(name+'.png'))
  report['exports'][name]={'pdffonts':output,'png_sha256':sha(png),'pdf_sha256':sha(pdf),'all_fonts_embedded':True};doc.close()
 if sync:
  b.DEST.mkdir(parents=True,exist_ok=True)
  for name in b.NAMES:
   for ext in ['png','pdf']:
    src=OUT/(name+'.'+ext);shutil.copy2(src,b.DEST/src.name);assert sha(src)==sha(b.DEST/src.name)
    if ext=='png':shutil.copy2(src,b.BRAIN/src.name);assert sha(src)==sha(b.BRAIN/src.name)
 report.update(passed=all(targets.values()),figure_checks_passed=True,synced=sync)
 rp=OUT/'trc_figures_v6_verification.json';rp.write_text(json.dumps(report,indent=2)+'\n')
 sums=OUT/'trc_figures_v6_SHA256SUMS.txt';sums.write_text(''.join(f'{sha(OUT/(n+"."+e))}  {n}.{e}\n' for n in b.NAMES for e in ['pdf','png']))
 if sync:
  for pth in [rp,sums,OUT/'trc_figures_v6_manifest.json',ROOT/'stage10_evidence/frozen_before_eval.json']:shutil.copy2(pth,b.DEST/pth.name)
  for src in [ROOT/'stage10_evidence/trc_master_results.json',OUT/'fig7_showcase_facts.json']:
   shutil.copy2(src,b.DEST.parent/src.name);assert sha(src)==sha(b.DEST.parent/src.name)
  archive=ROOT/'paper_trc/trc_figures_v6_suite.zip'
  with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
   for n in b.NAMES:
    for e in ['pdf','png']:z.write(OUT/(n+'.'+e),'figures/'+n+'.'+e)
   for pth in [rp,sums,OUT/'trc_figures_v6_manifest.json',OUT/'fig7_showcase_facts.json']:z.write(pth,'figures/'+pth.name)
   for script in ['build_trc_figures_v6.py','verify_trc_figures_v6.py']:z.write(ROOT/'scripts'/script,'scripts/'+script)
   z.write(ROOT/'stage10_evidence/frozen_before_eval.json','figures/trc_figures_v6_input_lock.json')
  with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 print(json.dumps({'passed':report['passed'],'figures':12,'protected_files':len(protected),'numeric_checks':numeric_checks,'synced':sync}))
 if require_targets:assert all(targets.values()),('Stage 10 empirical targets not met',targets)
 return report
def benchmark_targets(d):
 assert d['complete'] and not d['missing']
 methods=d['method_groups']['sota'];ours=d['tables']['Ours']['Overall']
 targets={}
 for m in methods:
  rs=d['scenarios'][m];assert len(rs)==36
  assert all(r['vehicle_manifest_identity'] and r['hdv_control_commands']==0 for r in rs)
  if m=='Ours':continue
  for metric in ('waiting_time','time_loss'):
   targets[f'Ours_strictly_beats_{m}_{metric}']=ours['ICV'][metric]<d['tables'][m]['Overall']['ICV'][metric]
  targets[f'Ours_no_more_collisions_than_{m}']=ours['icv_collisions']<=d['tables'][m]['Overall']['icv_collisions']
  targets[f'Ours_strictly_fewer_harsh_brakes_than_{m}']=ours['emergency_braking']<d['tables'][m]['Overall']['emergency_braking']
 for m in ['FCFS-AIM','VP-DFST','Ours']:
  targets[f'{m}_zero_early_terminations']=d['tables'][m]['Overall']['terminated_early_scenarios']==0
  targets[f'{m}_all_completed']=d['tables'][m]['Overall']['All']['unfinished']==0
 targets['Ours_beats_A0_time_loss']=d['tables']['Ours']['Overall']['ICV']['time_loss']<d['tables']['A0_CGC_Statutory']['Overall']['ICV']['time_loss']
 targets['Ours_beats_NoOccWM_time_loss']=d['tables']['Ours']['Overall']['ICV']['time_loss']<d['tables']['A_NoOccWM']['Overall']['ICV']['time_loss']
 targets['Ours_icv_collisions_le_1']=ours['icv_collisions']<=1
 targets['Ours_all_vehicles_completed']=ours['All']['unfinished']==ours['All']['unspawned']==0
 return targets

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--sync',action='store_true');ap.add_argument('--report-unmet-targets',action='store_true',help='Publish measured figures with a FAILED empirical-target report; never mark failed targets as passed.')
 args=ap.parse_args();verify(args.sync,require_targets=not args.report_unmet_targets)
