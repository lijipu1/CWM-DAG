#!/usr/bin/env python3
"""Recompute layout, numerical payloads, PDF fonts and synchronized hashes."""
from pathlib import Path
import argparse,hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import build_trc_figures_v7 as b

def verify(sync=False):
 from scripts.stage11_resources import protect_worker,wait_for_memory
 protect_worker();wait_for_memory()
 import pymupdf as fitz
 from PIL import Image
 m=json.loads((b.QA/'manifest.json').read_text())
 assert m['builder_sha256']==b.sha(b.__file__)
 for p,h in m['inputs_sha256'].items():assert b.sha(ROOT/p)==h,p
 assert len(m['layout_checks'])==13
 b.load();b.NO_EXPORT=True
 for n in range(1,14):getattr(b,f'fig{n}')()
 assert b.clean(b.PAYLOAD)==m['numeric_payload'],'Recomputed numeric payload differs'
 assert b.clean(b.AUDIT)==m['layout_checks'],'Recomputed layout differs'
 for name,a in b.AUDIT.items():
  assert not a['errors'],(name,a['errors'])
  assert not a['text_collisions'],(name,a['text_collisions'])
 assert b.AUDIT[b.NAMES[6]]['figsize']==[13.6,8.4]
 assert b.AUDIT[b.NAMES[7]]['figsize'][1]==13.8
 assert b.AUDIT[b.NAMES[7]]['uniform_asphalt_panels']==12
 assert b.AUDIT[b.NAMES[7]]['legend_header_gap_px']>=40
 # Independent direct aggregation of the plotted SOTA curves.
 data=json.loads((ROOT/'stage11_evidence/trc_stage11_master_results.json').read_text());checks=0
 m1=json.loads((ROOT/'stage11_evidence/m1_summary.json').read_text())
 phase=m['numeric_payload']['fig5']
 assert phase['p_star_waiting']==[m1['crossovers']['by_flow'][str(q)]['p_star_by_metric']['All_waiting_time'] for q in b.FLOWS]
 assert phase['p_star_joint']==[m1['crossovers']['by_flow'][str(q)]['p_star_joint'] for q in b.FLOWS]
 assert phase['Q_crit_grid']==m1['crossovers']['Q_crit_grid']
 for metric,key in [('p_star_waiting','waiting'),('p_star_joint','joint')]:
  assert phase['boundaries'][key]==[b.PENS.index(p)-.5 if p in b.PENS else 5.5 for p in phase[metric]]
 for i,q in enumerate(b.FLOWS):
  for j,p in enumerate(b.PENS):
   cell=m1['tables'][str(q)][str(p)]
   assert phase['gain'][i][j]==cell['Signal-Control']['All']['waiting_time']-cell['Ours']['All']['waiting_time']
   assert phase['incomplete'][6*i+j]==any(cell[k]['completion_pct']<100 for k in ('Ours','Signal-Control'))
   checks+=1
 assert len(data['benchmark_cases'])==54
 assert data['strict_joint_50_summary']['scenario_count']==50
 for q in m['numeric_payload']['fig6/flows']:
  for metric in ('waiting_time','time_loss'):
   for method in b.SOTA:
    cell=m['numeric_payload'][f'fig6/{q}/{metric}/{method}']
    for p,value in zip(cell['p'],cell['values']):
     rs=[r for r in data['scenarios'][method] if r['case'][0]==q and r['case'][1]==p]
     expected=sum(r['groups']['ICV'][metric+'_sum'] for r in rs)/sum(r['groups']['ICV']['n'] for r in rs)
     assert value==expected;checks+=1
 output={};render=b.QA/'pdf_render';render.mkdir(exist_ok=True)
 for n,name in enumerate(b.NAMES,1):
  pdf=b.OUT/(name+'.pdf');png=b.OUT/(name+'.png')
  for p in (pdf,png):assert b.sha(p)==m['outputs'][p.name]
  doc=fitz.open(pdf);assert len(doc)==1;page=doc[0]
  fonts=page.get_fonts(full=True);assert fonts
  for font in fonts:
   assert 'TimesNewRoman' in font[3].replace('-',''),'Non-Times font: '+str(font)
   assert doc.extract_font(font[0])[3],'Unembedded font'
  spans=[s for block in page.get_text('dict')['blocks'] if block['type']==0 for line in block['lines'] for s in line['spans']]
  assert spans and all(s['color']==0 for s in spans),'Nonblack text'
  if n in range(1,14):assert not any(word in page.get_text().lower() for word in ('gpu','cuda','vmap'))
  assert not page.get_images(),'PDF must retain native vector geometry'
  with Image.open(png) as image:
   assert all(abs(v-300)<.01 for v in image.info['dpi'])
   assert abs(image.width-page.rect.width/72*300)<=1
   assert abs(image.height-page.rect.height/72*300)<=1
  page.get_pixmap(matrix=fitz.Matrix(1.2,1.2),alpha=False).save(render/(name+'.png'))
  output[name]=dict(pdf_sha256=b.sha(pdf),png_sha256=b.sha(png),fonts=[x[3] for x in fonts],all_text_black=True,vector=True)
  doc.close()
 if sync:
  for name in b.NAMES:
   for ext in ('pdf','png'):
    src=b.OUT/(name+'.'+ext);dst=b.BRAIN/src.name;shutil.copy2(src,dst);assert b.sha(dst)==b.sha(src)
 report=dict(passed=True,figures=13,numeric_checks=checks,layout_recomputed=True,synced=sync,outputs=output,
             scope='Figure integrity and layout; empirical scientific target failures remain reported separately in M1/M2.')
 (b.QA/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
 if sync:
  for p in (b.QA/'manifest.json',b.QA/'verification.json'):
   for destination in (b.BRAIN/('trc_v7_'+p.name),b.OUT/('trc_figures_v7_'+p.name)):
    shutil.copy2(p,destination);assert b.sha(destination)==b.sha(p)
 print(json.dumps(dict(passed=True,figures=13,numeric_checks=checks,synced=sync)))
 return report

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--sync',action='store_true');args=ap.parse_args();verify(args.sync)
