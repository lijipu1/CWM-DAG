"""Start the preregistered second round only after the first round has closed."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory,worker_environment
from scripts.stage12_resources import ResourceMonitor,worker_admission
from scripts.stage12_benchmark import EVIDENCE,write


def main():
    protect_worker();wait_for_memory()
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        while not (EVIDENCE/'operator_search_results.json').exists():time.sleep(5)
        result=json.loads((EVIDENCE/'operator_search_results.json').read_text())
        if result['genuine_consistent_gain']:
            write(EVIDENCE/'operator_evolution_skipped.json',dict(reason='The first preregistered round met the gain criterion.'))
            return
        with (EVIDENCE/'operator_evolution_dispatch.log').open('x') as log,worker_admission():
            child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts/stage12_operator_evolution.py')],
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,**worker_environment()))
        code=child.wait()
        write(EVIDENCE/'operator_evolution_dispatch_result.json',dict(returncode=code))


if __name__=='__main__':main()
