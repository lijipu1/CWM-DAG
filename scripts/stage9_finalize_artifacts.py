"""Resume-safe artifact build after all real benchmark and profile runs exist."""
from pathlib import Path
import sys,json,time,subprocess,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage9_benchmark import OUT,EVIDENCE,CASES,case_name,write,sha

def run(script):
    print('RUN',script,flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts'/script)],cwd=ROOT,check=True)

def main():
    while True:
        validation=sum((OUT/case_name(c)/'VTL-Phase/complete.json').exists() for c in CASES)
        profiles=len(list((OUT/'latency_profile').glob('*/*/complete.json')))
        if validation==36 and profiles==24:break
        print('WAIT real completed VTL',validation,'/36; latency',profiles,'/24',flush=True);time.sleep(30)
    marker=EVIDENCE/'vtl_metric_refresh.json'
    if not marker.exists():
        moved=[]
        for c in CASES:
            p=EVIDENCE/'metrics'/case_name(c)/'VTL-Phase.json'
            if p.exists():
                dest=EVIDENCE/'metrics_superseded'/case_name(c)/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
                assert not dest.exists();shutil.move(p,dest);moved.append(str(dest.relative_to(ROOT)))
        write(marker,{'reason':'Recompute all VTL diagnostics from final complete output, independently of early metric caches','archived':moved})
    run('stage9_metrics_batch.py');run('stage9_latency.py')
    p=EVIDENCE/'trc_master_results.json'
    if p.exists() and not json.loads(p.read_text())['complete']:
        dest=EVIDENCE/'intermediate/trc_master_results.partial.json';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    run('stage9_metrics.py');run('stage9_generate_trc_figures.py');run('stage9_build_manuscripts.py');run('stage9_verify_manuscript.py')
    with (EVIDENCE/'latex_final.log').open('w') as f:
        subprocess.run([str(ROOT/'.runtime_tmp/tectonic/tectonic'),'--keep-logs','--keep-intermediates',str(ROOT/'paper_trc/main_trc.tex')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('ARTIFACT BUILD COMPLETE; visual QA, report, delivery, and commit still required.',flush=True)
if __name__=='__main__':main()
