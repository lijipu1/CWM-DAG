"""Archive the unsuccessful research revision; this is not an official freeze."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage7_tail_diagnosis import sha,write

def main():
    common=Path(subprocess.check_output(['git','rev-parse','--path-format=absolute','--git-common-dir'],cwd=ROOT,text=True).strip())
    assert common==ROOT/'.git' and not (common/'objects/info/alternates').exists()
    before=json.loads((ROOT/'stage7_evidence/before.json').read_text())
    files=set()
    for directory in ('src','scripts','tests','configs'):
        files.update(p for p in (ROOT/directory).rglob('*') if p.is_file() and p.suffix in ('.py','.yaml','.json'))
    for pattern in ('L7_*.json','R7_*.json'):
        files.update((ROOT/'outputs/stage7_evolution_v1').glob(pattern))
    files.update(ROOT/p for p in before['assets'])
    selection=json.loads((ROOT/'outputs/stage7_gpu_dreamer/checkpoint_selection.json').read_text())
    files.add(Path(selection['path']))
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
    old=json.loads((ROOT/'stage7_evidence/historical_git_after_remediation.json').read_text())
    git_root=Path(old['directory'])
    current={str(p.relative_to(git_root)):sha(p) for p in git_root.rglob('*') if p.is_file()}
    changed=sorted(p for p in set(current)|set(old['files']) if current.get(p)!=old['files'].get(p))
    write(ROOT/'stage7_evidence/research_snapshot.json',dict(time=time.time(),purpose='Archive an unaccepted research result, not authorization for DEV or official evaluation',
        official_freeze=False,official_validation_attempts=0,
        parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
        independent_git_directory=str(common),historical_git_changes_after_remediation=changed,
        earlier_historical_git_write_violation_remains=True,files=hashes))
    assert not changed, 'Historical Git metadata changed after isolation; investigate before committing'
    result_path=ROOT/'stage7_evidence/result.json'
    result=json.loads(result_path.read_text())
    result['research_snapshot']=dict(path='stage7_evidence/research_snapshot.json',
        sha256=sha(ROOT/'stage7_evidence/research_snapshot.json'),hashed_files=len(hashes),
        official_freeze=False,historical_git_changes_after_remediation=changed)
    result['delivery']=dict(workspace_reports=['stage7_evidence/report.md','stage7_evidence/result.json'],
        external_scratch_copies_written=False,
        external_status='Pending clarification: exclusive-workspace rule conflicts with explicit outside scratch destinations.')
    write(result_path,result)
    print(json.dumps(dict(hashed_files=len(hashes),historical_git_changes_after_remediation=changed)))

if __name__=='__main__':main()
