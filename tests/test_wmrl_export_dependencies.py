from pathlib import Path
import subprocess
from scripts.wmrl_export_frozen_runtime import complete_sources


def create(root,text):
    (root/'src/wmrl').mkdir(parents=True);(root/'scripts').mkdir()
    (root/'src/child.py').write_text(text)
    (root/'scripts/main.py').write_text('from src import child\n')
    subprocess.run(['git','init','-q'],cwd=root,check=True)
    subprocess.run(['git','add','.'],cwd=root,check=True)
    subprocess.run(['git','-c','user.name=test','-c','user.email=test@example.invalid','commit','-qm','fixture'],cwd=root,check=True)
    return root/'scripts/main.py'


def test_transitive_imports_keep_worktree_versions(tmp_path):
    import hashlib
    first=create(tmp_path/'first','VERSION=1\n');second=create(tmp_path/'second','VERSION=2\n')
    sources={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (first,second)}
    checks=complete_sources(sources)
    assert len(sources)==4 and len(checks)==2
    assert sources[first.parents[1]/'src/child.py']!=sources[second.parents[1]/'src/child.py']


def test_uncommitted_dependency_rejected(tmp_path):
    import pytest,hashlib
    first=create(tmp_path/'first','VERSION=1\n')
    (first.parents[1]/'src/child.py').write_text('VERSION=2\n')
    with pytest.raises(ValueError,match='Uncommitted runtime dependency'):
        complete_sources({first:hashlib.sha256(first.read_bytes()).hexdigest()})
