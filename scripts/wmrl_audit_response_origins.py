#!/usr/bin/env python3
"""Count distinct teacher clocks without treating durations/actions as new starts."""
from pathlib import Path
import argparse, hashlib, json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.wmrl_atomic_json import write


def group_origins(records):
    groups = {}
    for row in records:
        key = (row['teacher'],row['time_s'])
        group = groups.setdefault(key,dict(teacher=key[0],time_s=key[1],
            observation_sha256=row['observation_sha256'],records=0,cases=0,durations=[],sources=[]))
        if group['observation_sha256'] != row['observation_sha256']:
            raise ValueError('The same teacher clock has different initial observations')
        group['records'] += 1; group['cases'] += row['cases']
        group['durations'] = sorted(set(group['durations'])|set(row['durations']))
        group['sources'].append(row['source'])
    return list(groups.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--responses',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    records=[];hashes={};counts={}
    for root in args.responses:
        protocol_path=root/'protocol.json';protocol=json.loads(protocol_path.read_text())
        if not protocol.get('verified_full_completion'):
            raise ValueError('Require complete verified response sources')
        hashes[str(protocol_path)]=hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        before=len(records)
        for done_path in sorted((root/'train').rglob('done.json')):
            done=json.loads(done_path.read_text());teacher=str(Path(done['pair']).resolve())
            source=done_path.parent/'forks.jsonl';data=source.read_bytes()
            hashes[str(source)]=hashlib.sha256(data).hexdigest()
            hashes[str(done_path)]=hashlib.sha256(done_path.read_bytes()).hexdigest()
            for line in data.splitlines():
                if not line.strip():continue
                record=json.loads(line);branches=[b for b in record['branches'] if b['option']!='teacher']
                records.append(dict(source=str(source),teacher=teacher,time_s=record['fork_time'],cases=len(branches),
                    observation_sha256=hashlib.sha256(json.dumps(record['observation'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                    durations=sorted({b['intervention_s'] for b in branches})))
        counts[str(root)]=len(records)-before
        print(json.dumps(dict(source=str(root),records=counts[str(root)])),flush=True)
    groups=group_origins(records)
    report=dict(scope='Distinct teacher/clock configurations; different clocks of one episode are still correlated. Statistical resampling must remain by whole seed.',
        records=len(records),cases=sum(r['cases'] for r in records),distinct_teacher_clocks=len(groups),
        duplicate_record_count=len(records)-len(groups),multiple_duration_origins=sum(len(r['durations'])>1 for r in groups),
        per_source_records=counts,groups=groups,input_sha256=hashes,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model_updated=False,formal_acceptance_evaluated=False)
    write(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('groups','input_sha256')}),flush=True)


if __name__=='__main__':main()
