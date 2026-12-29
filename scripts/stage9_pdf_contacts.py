"""Render every manuscript page and create contact sheets for visual review."""
from pathlib import Path
import sys,subprocess
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import EVIDENCE,write,sha

def main():
    pdf=ROOT/'paper_trc/main_trc.pdf';out=ROOT/'.runtime_tmp/stage9_pdf_final';out.mkdir(exist_ok=True)
    subprocess.run(['pdftoppm','-r','90','-png',str(pdf),str(out/'page')],check=True)
    pages=sorted(out.glob('page-*.png'));contacts=EVIDENCE/'pdf_qa';contacts.mkdir(exist_ok=True)
    for j in range(0,len(pages),6):
        canvas=Image.new('RGB',(1500,1460),'#dddddd');draw=ImageDraw.Draw(canvas)
        for k,p in enumerate(pages[j:j+6]):
            im=Image.open(p);im.thumbnail((490,690));x=k%3*500;y=k//3*730
            canvas.paste(im,(x,y+25));draw.text((x+10,y+5),p.stem,fill='black')
        canvas.save(contacts/f'contact_{j//6+1}.png')
    write(EVIDENCE/'pdf_render_manifest.json',{'pdf_sha256':sha(pdf),'pages_rendered':len(pages),'contact_sheets':{str(p.relative_to(ROOT)):sha(p) for p in contacts.glob('*.png')},'visual_review':'See visual_qa.json for the separately recorded inspection.'})
if __name__=='__main__':main()
