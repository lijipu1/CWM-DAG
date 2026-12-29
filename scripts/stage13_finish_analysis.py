"""Finish registered measurements and figures after all episode records exist."""
from pathlib import Path
import sys,subprocess,time,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args();environment()
    jobs=json.loads((EVIDENCE/'protocol.json').read_text())['jobs']
    while not all((OUT/j['group']/case_name(j['case'])/j['method']/'complete.json').exists() for j in jobs):
        if not a.wait:raise RuntimeError('Registered episodes remain incomplete')
        time.sleep(20)
    plot='/home/abc/Mjm/miniconda3/bin/python3'
    commands=[(PYTHON,'scripts/stage13_compress_fcd.py'),(PYTHON,'scripts/stage13_verify_adapters.py'),(PYTHON,'scripts/stage13_perception_negative_control.py'),(PYTHON,'scripts/stage13_trajectory_differences.py'),
        (PYTHON,'scripts/stage13_braking_continuity_audit.py'),(PYTHON,'scripts/stage13_routes_audit.py'),(PYTHON,'scripts/stage13_opportunities.py'),
        (PYTHON,'scripts/stage13_aggregate.py'),(plot,'scripts/verify_stage13_results.py'),
        (plot,'scripts/build_trc_figures_v9.py','--carry','--figures','7','8','9','11','13','15'),
        (plot,'scripts/verify_trc_figures_v9.py')]
    reports=[]
    for command in commands:
        memory_gate();started=time.time();result=subprocess.run([command[0],'-B',*command[1:]],cwd=ROOT,env=dict(os.environ,**worker_environment()))
        reports.append(dict(command=list(command),returncode=result.returncode,seconds=time.time()-started))
        write(OUT/'analysis_finish_status.json',dict(complete=False,steps=reports))
        if result.returncode:raise RuntimeError('Analysis/QA failed: '+command[1])
    write(OUT/'analysis_finish_status.json',dict(complete=True,steps=reports,visual_review_and_git_commit_pending=True))

if __name__=='__main__':main()
