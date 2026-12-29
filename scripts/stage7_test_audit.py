"""Classify actual full-suite failures without changing their outcomes."""
from collections import Counter
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'stage7_evidence'

def main():
    log=E/'full_pytest_isolated_v4_retry2.log'
    text=log.read_text()
    summary=re.search(r'(\d+) failed, (\d+) passed, (\d+) skipped, (\d+) warnings in ([\d.]+)s',text)
    assert summary, 'The full suite has not finished'
    names=re.findall(r'^FAILED (.+)$',text,re.M)
    sections=re.split(r'^_+ (test\S+.*?) _+\s*$',text,flags=re.M)
    failures=[]
    for i in range(1,len(sections),2):
        name,body=sections[i:i+2]
        if 'Stage 7 isolation rejected real SUMO' in body:category='forbidden_simulation_rejected'
        elif 'Read-only file system' in body:category='protected_output_write_rejected'
        elif "SUMO executable 'sumo' was not found" in body:category='sumo_cli_missing'
        elif 'FileNotFoundError' in body or 'Missing integration audit' in body:category='missing_artifact_or_file'
        else:category='other_assertion_or_runtime_failure'
        errors=[line for line in body.splitlines() if line.startswith('E ')][:5]
        failures.append(dict(test=name,category=category,errors=errors))
    result=dict(full_suite_passed=False,exit_code=1,failed=int(summary[1]),passed=int(summary[2]),
        skipped=int(summary[3]),warnings=int(summary[4]),seconds=float(summary[5]),
        exit_code_source='Observed exec session 14024 completion: exit_code=1',
        categories=dict(Counter(f['category'] for f in failures)),failure_sections=len(failures),
        failed_test_names=names,failures=failures,
        classification_note='Text-based diagnostic categories, not proof that all failures predate Stage 7. No failure was converted to a pass or skip.')
    assert len(names)==result['failed']==len(failures)
    (E/'full_pytest_failure_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('failures','failed_test_names')}))

if __name__=='__main__':main()
