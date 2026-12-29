"""Point-in-time comparison of configuration files with a recorded Git commit.

This supplements older manifests. It is not a retrospective before-run hash.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


def audit(project):
    project = project.resolve(strict=True)
    commit = subprocess.check_output(['git', '-C', str(project), 'rev-parse', 'HEAD'], text=True).strip()
    archive = subprocess.check_output(['git', '-C', str(project), 'archive', commit, 'configs'])
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        for member in tree.getmembers():
            if not member.isfile():
                continue
            target = (project / member.name).resolve()
            if not target.is_relative_to(project / 'configs'):
                raise ValueError('Configuration path outside selected project')
            expected = tree.extractfile(member).read()
            actual = target.read_bytes() if target.is_file() else None
            files[member.name] = {
                'git_sha256': hashlib.sha256(expected).hexdigest(),
                'working_sha256': hashlib.sha256(actual).hexdigest() if actual is not None else None,
                'byte_identical': actual == expected,
                'equal_after_crlf_normalization': actual is not None
                    and actual.replace(b'\r\n', b'\n') == expected.replace(b'\r\n', b'\n'),
            }
    extras = sorted(p.relative_to(project).as_posix() for p in (project/'configs').rglob('*')
                    if p.is_file() and p.relative_to(project).as_posix() not in files)
    return {'project':str(project), 'commit':commit, 'files':files, 'untracked_config_files':extras,
            'all_bytes_match_commit':not extras and all(f['byte_identical'] for f in files.values()),
            'all_match_allowing_only_crlf':not extras and all(f['equal_after_crlf_normalization'] for f in files.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = {'scope':'point-in-time Git comparison; not a before-run attestation',
              'projects':[audit(root) for root in args.project_root]}
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2)
    for project in result['projects']:
        print(Path(project['project']).name, len(project['files']),
              project['all_bytes_match_commit'], project['all_match_allowing_only_crlf'])


if __name__=='__main__':
    main()
