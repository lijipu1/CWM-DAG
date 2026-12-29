from pathlib import Path
import requests,re,json,html,time
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'stage9_evidence/references'
SOURCES={
'schulman2015':'https://proceedings.mlr.press/v37/schulman15.html',
'haarnoja2018':'https://proceedings.mlr.press/v80/haarnoja18b.html',
'hafner2019':'https://proceedings.mlr.press/v97/hafner19a.html',
'iqbal2019':'https://proceedings.mlr.press/v97/iqbal19a.html',
'rashid2018':'https://proceedings.mlr.press/v80/rashid18a.html',
'yu2022':'https://proceedings.neurips.cc/paper_files/paper/19109-/bibtex',
'ma2024':'https://proceedings.iclr.cc/paper_files/paper/5493-/bibtex',
'lowe2017':'https://proceedings.neurips.cc/paper_files/paper/2017/file/68a9750337a418a86fe06c1991a1d64c-Bibtex.bib',
'romano2019':'https://proceedings.neurips.cc/paper_files/paper/2019/file/5103c3584b063c431bd1268e9b5e76fb-Bibtex.bib',
'wang2020':'https://proceedings.mlr.press/v115/wang20b.html',
}
def escape(s):return re.sub('<[^>]+>','',html.unescape(str(s))).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('®','')

def main():
    bib={};audit={}
    for p in sorted(D.glob('*.json')):
        x=json.loads(p.read_text())
        if 'metadata' not in x:continue
        m=x['metadata'];key=p.stem.replace('_verified','')
        if (x['match_score']<.99 and key!='malikopoulos2018') or key in SOURCES or key in ('gettman2008','li2014','schulman2015','holm1979'):continue
        year=m.get('published-print',m.get('published',m['issued']))['date-parts'][0][0]
        authors=' and '.join(a.get('family',a.get('name',''))+(', '+a['given'] if a.get('given') else '') for a in m.get('author',[]))
        fields={'title':m['title'][0],'author':authors,'year':year,'doi':m['DOI'],'url':'https://doi.org/'+m['DOI']}
        venue='booktitle' if m['type']=='proceedings-article' else 'journal';fields[venue]=' '.join(m.get('container-title',[]))
        for k in ('volume','issue','page'):
            if k in m:fields[{'issue':'number','page':'pages'}.get(k,k)]=m[k]
        bib[key]='@'+('inproceedings' if venue=='booktitle' else 'article')+'{'+key+',\n'+',\n'.join('  '+k+' = {'+escape(v)+'}' for k,v in fields.items())+'\n}'
        audit[key]=dict(source=x['source'],verified_title=fields['title'],year=year,peer_reviewed=True)
    for key,url in SOURCES.items():
        cache=D/(key+'_publisher.txt')
        if cache.exists():text=cache.read_text()
        else:
            r=requests.get(url,timeout=60);r.raise_for_status();text=r.text;cache.write_text(text)
        if text.lstrip().startswith('@'):entry=text
        else:
            soup=BeautifulSoup(text,'html.parser');entry=next((e.get_text() for e in soup.find_all(['pre','code']) if e.get_text().strip().startswith('@InProceedings')),None)
        if not entry:raise ValueError(key)
        entry=re.sub(r'(@\w+\{)[^,]+,',lambda m:m[1]+key+',',entry,count=1)
        # Abstracts are not bibliography fields; omit long licensed descriptions.
        lines=entry.splitlines();lines=[l for l in lines if not re.match(r'\s*abstract\s*=',l)]
        bib[key]='\n'.join(lines);audit[key]=dict(source=url,peer_reviewed=True)
    bib['holm1979']=r'''@article{holm1979,
 author={Holm, Sture}, title={A Simple Sequentially Rejective Multiple Test Procedure},
 journal={Scandinavian Journal of Statistics}, volume={6}, number={2}, pages={65--70}, year={1979},
 url={https://www.jstor.org/stable/4615733}}'''
    audit['holm1979']=dict(source='https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf',peer_reviewed=True)
    bib['schulman2017']=r'''@misc{schulman2017,
 author={Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
 title={Proximal Policy Optimization Algorithms}, year={2017}, eprint={1707.06347}, archivePrefix={arXiv},
 note={Technical report; not a peer-reviewed journal article}, url={https://arxiv.org/abs/1707.06347}}'''
    audit['schulman2017']=dict(source='https://arxiv.org/abs/1707.06347',peer_reviewed=False)
    formatted=[]
    for entry in bib.values():
        lines=[]
        for line in entry.splitlines():
            if re.search(r'\btitle\s*=',line):line=re.sub(r'\b(PPO|SUMO|IDM|Eureka|FunSearch|QMIX)\b',lambda m:'{'+m[1]+'}',line)
            lines.append(line.replace('WU, YI','Wu, Yi').replace('anandkumar, anima','Anandkumar, Anima'))
        formatted.append('\n'.join(lines))
    (ROOT/'paper_trc/references.bib').write_text('\n\n'.join(formatted)+'\n')
    (D/'verification.json').write_text(json.dumps(audit,indent=2))
    print('references',len(bib),'peer-reviewed',sum(x['peer_reviewed'] for x in audit.values()))
if __name__=='__main__':main()
