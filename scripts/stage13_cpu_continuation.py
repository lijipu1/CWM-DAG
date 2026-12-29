"""Release completed static CPU queues into a shared pending-job queue."""
from pathlib import Path
import sys,argparse,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *
from scripts.stage13_worker_handoff import alive,register
from scripts.stage13_dispatch import start

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=int,required=True);p.add_argument('--index',type=int,required=True);a=p.parse_args()
    environment();register(os.getpid())
    while alive(a.previous):time.sleep(5)
    child=start(dict(shared_queue=str(OUT/'shared_cpu_jobs.json')),f'shared_cpu_{a.index}',None,True)
    register(child.pid)
    write(OUT/f'shared_cpu_{a.index}_continuation.json',dict(previous=a.previous,pid=child.pid,time=time.time()))

if __name__=='__main__':main()
