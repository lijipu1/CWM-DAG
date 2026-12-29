#!/usr/bin/env python3
"""Verify the twelve V4 exports and optionally sync the user-requested copies."""
from pathlib import Path
import argparse, hashlib, json, shutil, subprocess
import fitz
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper_trc/figures';QA=ROOT/'.runtime_tmp/trc_figures_v4'
BRAIN=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1')
DEST=BRAIN/'scratch/trc_paper/figures'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(sync=False):
 manifest=json.loads((OUT/'trc_figures_v4_manifest.json').read_text());names=manifest['figure_names'];assert len(names)==12
 assert len(manifest['layout_checks'])==12
 assert not any(any(v.values()) for v in manifest['layout_checks'].values())
 assert len(manifest['style_checks'])==12
 assert all(not v['violations'] and v['all_text_black'] for v in manifest['style_checks'].values())
 report={'version':'V4','export_checks':{},'layout_checks':manifest['layout_checks'],'style_checks':manifest['style_checks']}
 renders=QA/'pdf_render';renders.mkdir(exist_ok=True)
 for n in names:
  pdf=OUT/(n+'.pdf');png=OUT/(n+'.png');doc=fitz.open(pdf);assert len(doc)==1;page=doc[0]
  fonts=page.get_fonts(full=True);assert fonts
  assert all(any(x in f[3] for x in ('LiberationSerif','Times','STIX')) for f in fonts),fonts
  assert all('DejaVu' not in f[3] and f[2]!='Type3' for f in fonts),fonts
  assert all(len(doc.extract_font(f[0])[3])>0 for f in fonts)
  spans=[s for b in page.get_text('dict')['blocks'] if b['type']==0 for l in b['lines'] for s in l['spans']]
  assert all(s['color']==0 for s in spans),n
  assert not page.get_images(),n
  with Image.open(png) as im:
   size=im.size;dpi=im.info['dpi'];assert all(abs(x-300)<.01 for x in dpi)
   assert abs(size[0]-page.rect.width/72*300)<=1 and abs(size[1]-page.rect.height/72*300)<=1
  page.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False).save(renders/(n+'.png'))
  report['export_checks'][n]=dict(png_dimensions=size,png_dpi=dpi,pdf_embedded_fonts=[f[3] for f in fonts],embedded_serif_only=True,pdf_text_spans_all_pure_black=True,pdf_raster_images=0,png_sha256=sha(png),pdf_sha256=sha(pdf))
  doc.close()
 frozen=json.loads((ROOT/'stage8_evidence/frozen_before_eval.json').read_text())
 changed=[s for s,h in frozen['files'].items() if sha(s)!=h];assert not changed,changed
 protected={}
 for p in [ROOT/'paper_trc/main_trc.tex',ROOT/'paper_trc/manuscript_zh_trc.md']:
  assert p.read_bytes()==subprocess.check_output(['git','show','9660aad:'+str(p.relative_to(ROOT))],cwd=ROOT)
  protected[str(p.relative_to(ROOT))]=sha(p)
 facts=json.loads((OUT/'fig7_showcase_facts.json').read_text())
 assert facts['methods']['Ours']['ttc_below_1p5_frame_count']==0
 assert facts['methods']['Ours']['minimum_finite_projected_body_ttc_s']>=1.5
 assert facts['methods']['NonCoop-Rule']['ttc_below_1p5_frame_count']>0
 assert all(v['replay_audit']['all_logged_frames_match_official'] and v['replay_audit']['max_xyz_speed_rounding_error']<.001 for v in facts['methods'].values())
 report.update(protected_manuscripts_unchanged=protected,frozen_inputs_verified=len(frozen['files']),showcase_replay_frames=sum(v['replay_audit']['matched_vehicle_frames'] for v in facts['methods'].values()),showcase_replay_max_error=max(v['replay_audit']['max_xyz_speed_rounding_error'] for v in facts['methods'].values()),selection_limitations=facts['limitations'])
 inventory=json.loads((QA/'scan_inventory.json').read_text());assert len(inventory)==108;assert len({tuple(v['case']) for v in inventory})==36
 report['selection_scan']={'scenarios':36,'trajectory_csv_files':108,'source_rows':sum(v['rows'] for v in inventory),'inventory_sha256':sha(QA/'scan_inventory.json')}
 if sync:
  DEST.mkdir(parents=True,exist_ok=True)
  for n in names:
   for ext in ['pdf','png']:
    p=OUT/(n+'.'+ext);shutil.copy2(p,DEST/p.name);assert sha(p)==sha(DEST/p.name)
    if ext=='png':shutil.copy2(p,BRAIN/p.name);assert sha(p)==sha(BRAIN/p.name)
   report['export_checks'][n]['all_requested_copies_sha256_equal']=True
  shutil.copy2(OUT/'fig7_showcase_facts.json',BRAIN/'scratch/trc_paper/fig7_showcase_facts.json')
  assert sha(OUT/'fig7_showcase_facts.json')==sha(BRAIN/'scratch/trc_paper/fig7_showcase_facts.json')
 report['synced']=sync;report['passed']=True
 target=OUT/'trc_figures_v4_export_verification.json';target.write_text(json.dumps(report,indent=2)+'\n')
 sums=''.join(f'{sha(OUT/(n+"."+ext))}  {n}.{ext}\n' for n in names for ext in ['pdf','png'])
 (OUT/'trc_figures_v4_SHA256SUMS.txt').write_text(sums)
 if sync:
  for p in [target,OUT/'trc_figures_v4_manifest.json',OUT/'trc_figures_v4_SHA256SUMS.txt']:
   shutil.copy2(p,DEST/p.name)
 print(json.dumps({'passed':True,'figures':12,'serif_embedded':True,'all_pdf_text_pure_black':True,'overflows':0,'text_collisions':0,'replay_frames':report['showcase_replay_frames'],'synced':sync},indent=2))
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--sync',action='store_true');a=p.parse_args();verify(a.sync)
