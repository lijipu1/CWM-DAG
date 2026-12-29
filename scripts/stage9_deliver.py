"""Copy only reviewed Stage 9 artifacts to the explicitly authorized scratch path."""
from pathlib import Path
import sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import EVIDENCE,sha,write
DEST=Path('/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1/scratch/trc_paper')

def main():
    audit=json.loads((EVIDENCE/'manuscript_audit.json').read_text());visual=json.loads((EVIDENCE/'visual_qa.json').read_text());tests=json.loads((EVIDENCE/'test_summary.json').read_text())
    assert audit['passed'] and visual['passed']
    assert audit['master_sha256']==sha(EVIDENCE/'trc_master_results.json')
    assert visual['pdf_sha256']==sha(ROOT/'paper_trc/main_trc.pdf')
    assert ' in ' in tests['tests_full.log'],'Wait for the complete unit-suite result; failures remain disclosed.'
    paths=[ROOT/'paper_trc'/p for p in ['main_trc.tex','references.bib','manuscript_zh_trc.md','main_trc.pdf','README.md']]
    paths+=sorted((ROOT/'paper_trc/figures').glob('*.png'))+sorted((ROOT/'paper_trc/figures').glob('*.pdf'))
    paths+=[EVIDENCE/p for p in ['report.md','trc_master_results.json','manuscript_audit.json','visual_qa.json','test_summary.json']]
    manifest={}
    for p in paths:
        rel=Path('figures')/p.name if p.parent.name=='figures' else Path(p.name)
        target=DEST/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        assert sha(p)==sha(target)
        manifest[str(rel)]={'source':str(p.relative_to(ROOT)),'sha256':sha(target),'bytes':target.stat().st_size}
    write(EVIDENCE/'delivery_manifest.json',{'destination':str(DEST),'files':manifest,'verified':True})
    print(f'Copied and SHA256-verified {len(paths)} files to {DEST}')
if __name__=='__main__':main()
