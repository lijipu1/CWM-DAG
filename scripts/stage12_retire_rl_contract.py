"""Drain the paused old dispatcher and preserve all superseded RL evidence."""
from pathlib import Path
import json,os,signal,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker,wait_for_memory
from scripts.stage12_resources import ResourceMonitor
from scripts.stage12_benchmark import EVIDENCE,OUT,sha,write
REV=EVIDENCE/'revisions/rl_admission_v3'
RL=('PPO','MAPPO','SAC','DreamerV3-Actor')


def processes():
    result={}
    for path in Path('/proc').glob('[0-9]*'):
        try:
            args=[a.decode() for a in (path/'cmdline').read_bytes().split(b'\0') if a]
            status=(path/'status').read_text().splitlines()
            parent=int(next(r.split()[1] for r in status if r.startswith('PPid:')))
            result[int(path.name)]=dict(args=args,parent=parent)
        except (OSError,ValueError,StopIteration,UnicodeError):continue
    return result


def main():
    protect_worker();wait_for_memory()
    assert not (EVIDENCE/'rl_contract_retirement.json').exists()
    assert sha(ROOT/'scripts/stage12_config.py')==sha(REV/'stage12_config.py')
    old=json.loads((REV/'frozen_before_eval.json').read_text())
    assert sha(ROOT/'src/control/conflict_gap_controller.py')==old['controller_sha256']
    pid=json.loads((EVIDENCE/'rl_contract_review_pause.json').read_text())['dispatcher_pid']
    with ResourceMonitor(EVIDENCE/'resource_samples.jsonl'):
        while True:
            table=processes()
            live=[p for p,r in table.items() if str(ROOT/'scripts/stage12_m2_benchmark.py') in r['args']]
            if not live:break
            print('Waiting for unchanged episodes to finish:',live,flush=True);time.sleep(5)
        table=processes();dispatcher=table.get(pid)
        assert dispatcher and str(ROOT/'scripts/stage12_batch.py') in dispatcher['args'] and 'm2_sota' in dispatcher['args']
        descendants=set();pending={pid}
        while pending:
            children={p for p,r in table.items() if r['parent'] in pending}
            descendants.update(children);pending=children
        assert not any(str(ROOT/'scripts/stage12_m2_benchmark.py') in table[p]['args'] for p in descendants)
        write(EVIDENCE/'rl_contract_retirement_started.json',dict(time=time.time(),dispatcher=pid,
            remaining_metric_children=sorted(descendants),live_episode_workers=0,
            reason='End only the drained scheduler and its metric pool; preserve complete run outputs.'))
        # Hard-stop the paused scheduler so its ThreadPoolExecutor cannot drain
        # the remaining legacy-policy queue while handling KeyboardInterrupt.
        os.kill(pid,signal.SIGKILL)
        for child in descendants:
            try:os.kill(child,signal.SIGTERM)
            except ProcessLookupError:pass
        time.sleep(2)
        for child in descendants:
            current=processes().get(child)
            if current and current['args']==table[child]['args'] and current['args']:
                try:os.kill(child,signal.SIGKILL)
                except ProcessLookupError:pass
        relocations=[]
        def move(source,destination):
            if not source.exists():return
            assert not destination.exists(),destination
            destination.parent.mkdir(parents=True,exist_ok=True);source.rename(destination)
            relocations.append(dict(source=str(source.relative_to(ROOT)),destination=str(destination.relative_to(ROOT))))
        retained={};retired=[]
        for case in sorted((OUT/'m2_sota').iterdir()):
            if not case.is_dir():continue
            for directory in list(case.iterdir()):
                if not directory.is_dir():continue
                complete=directory/'complete.json'
                if directory.name in RL:
                    record=dict(original_path=str(directory.relative_to(ROOT)),method=directory.name)
                    if complete.exists():record.update(completion_sha256=sha(complete),result=json.loads(complete.read_text()))
                    destination=OUT/'superseded_receding_rl_m2_sota'/case.name/directory.name
                    move(directory,destination);record['archive_path']=str(destination.relative_to(ROOT));retired.append(record)
                    cache=EVIDENCE/'m2_metrics'/case.name/(directory.name+'.json')
                    move(cache,REV/'m2_metrics'/case.name/cache.name)
                elif complete.exists():retained[str(complete.relative_to(ROOT))]=sha(complete)
        for complete in (OUT/'scan').glob('*/*/complete.json'):
            retained[str(complete.relative_to(ROOT))]=sha(complete)
        assert sum('/scan/' in p for p in retained)==720
        training_records={str(p.relative_to(OUT/'m2_training')):sha(p)
            for p in (OUT/'m2_training').glob('*/*/complete.json')}
        assert len(training_records)==72
        move(OUT/'m2_training',OUT/'superseded_receding_rl_m2_training')
        move(EVIDENCE/'metrics_groups/m2_training',REV/'metrics_groups/m2_training')
        for method in ('PPO','MAPPO','SAC'):
            move(EVIDENCE/'rl_training'/method,REV/'rl_training'/method)
        for name in ('training_frozen_inputs.json','rl_training_processes.json','rl_training_integrity.json'):
            move(EVIDENCE/name,REV/name)
        malformed=[]
        for path in (EVIDENCE/'m2_metrics').glob('*/*.json'):
            try:json.loads(path.read_text())
            except json.JSONDecodeError:
                malformed.append(str(path.relative_to(ROOT)));move(path,REV/'interrupted_metric_cache'/path.parent.name/path.name)
        for record in retired:
            if 'completion_sha256' in record:
                assert sha(ROOT/record['archive_path']/'complete.json')==record['completion_sha256']
        for relative,digest in training_records.items():
            assert sha(OUT/'superseded_receding_rl_m2_training'/relative)==digest
        report=dict(time=time.time(),drained_before_source_change=True,retired_rl_runs=retired,
            retained_completion_sha256=retained,prior_training_completion_sha256=training_records,
            relocations=relocations,malformed_metric_caches_retained=malformed,
            prior_freeze_sha256=sha(REV/'frozen_before_eval.json'),controller_sha256=old['controller_sha256'])
        write(EVIDENCE/'rl_contract_retirement.json',report)
        print(json.dumps(dict(retired_rl_runs=len(retired),retained_runs=len(retained),prior_training_runs=72)),flush=True)


if __name__=='__main__':main()
