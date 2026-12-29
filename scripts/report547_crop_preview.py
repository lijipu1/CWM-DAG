"""Locate section pages after Word has rendered the final revision view."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'outputs/report547_tool_libs'))
import pymupdf


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('preview',type=Path);a=p.parse_args()
    full=Path(str(a.preview)+'.full.pdf')
    with pymupdf.open(full) as d:
        texts=[re.sub(r'\s+','',p.get_text()) for p in d]
        start=max(i for i,t in enumerate(texts) if '5.4.7路口对向行驶车辆的无保护左转' in t)
        end=next(i for i in range(start+1,len(d)) if '5.4.8无信号匝道' in texts[i])
        selected=pymupdf.open();selected.insert_pdf(d,from_page=start,to_page=end);selected.save(a.preview);selected.close()
        combined=''.join(texts[start:end+1])
        for value in ['算法7','41.87','474','510','451','490','51/1453','24.2','32.07']:
            assert value in combined,value
        evidence={'whole_report_pdf_pages':len(d),'section_pdf_start_page_1based':start+1,
                  'section_pdf_end_page_1based':end+1,'selection':'Actual rendered PDF headings; final view of existing tracked revisions.',
                  'body_heading_and_algorithm_and_results_present':True,'boundary_includes_next_section_heading':True}
    (a.preview.parent/'pdf_export_pages.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(evidence,ensure_ascii=False))


if __name__=='__main__':main()
