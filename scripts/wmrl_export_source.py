#!/usr/bin/env python3
"""Export real source bytes, including local Python imports, into a review TXT."""
from pathlib import Path
import argparse,ast,hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1]


def dependencies(path,root=ROOT):
    if path.suffix!='.py':return set()
    parts=path.relative_to(root).with_suffix('').parts
    package=parts[:-1];result=set()
    def include(name):
        if name.split('.')[0] not in ('src','scripts','tests'):return
        p=root.joinpath(*name.split('.'))
        for candidate in (p.with_suffix('.py'),p/'__init__.py'):
            if candidate.is_file():result.add(candidate)
        for depth in range(1,len(name.split('.'))):
            candidate=root.joinpath(*name.split('.')[:depth],'__init__.py')
            if candidate.is_file():result.add(candidate)
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node,ast.Import):
            for alias in node.names:include(alias.name)
        elif isinstance(node,ast.ImportFrom):
            base='.'.join(package[:len(package)-node.level+1]) if node.level else ''
            module='.'.join(p for p in (base,node.module) if p)
            include(module)
            for alias in node.names:include(module+'.'+alias.name)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();previous=json.loads(a.manifest.read_text())
    # A committed module move must not strand the previous export manifest.
    # Resolve only Git-recorded renames; an unexplained missing source still fails.
    changes=subprocess.check_output(['git','diff','--name-status','-z','-M',previous['commit'],'HEAD','--'],cwd=ROOT).decode().split('\0')
    renames={};i=0
    while i<len(changes) and changes[i]:
        status=changes[i];i+=1
        if status.startswith(('R','C')):
            old,new=changes[i:i+2];i+=2
            if status.startswith('R'):renames[old]=new
        else:i+=1
    resolved={}
    for row in previous['manifest']:
        name=row['path']
        if not (ROOT/name).is_file():
            if name not in renames or not (ROOT/renames[name]).is_file():raise FileNotFoundError(ROOT/name)
            resolved[name]=renames[name]
    paths={ROOT/resolved.get(r['path'],r['path']) for r in previous['manifest']}
    for pattern in ('src/wmrl/*.py','scripts/wmrl*.py','tests/test_wmrl*.py'):paths.update(ROOT.glob(pattern))
    pending=list(paths)
    while pending:
        for p in dependencies(pending.pop())-paths:paths.add(p);pending.append(p)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    content=[('当前世界模型、策略、控制、实验与验收源码审阅包\n'
              '每节包含原文件完整字节；同时包含这些Python文件的静态本地依赖。权重、回放和第三方包不作为源代码复制。\n'
              '实验是否通过以对应protocol/报告为准，不由源码导出表示。\nGit基准：'+commit+'\n\n').encode()]
    manifest=[];positions=[];offset=len(content[0])
    for path in sorted(paths):
        data=path.read_bytes();name=str(path.relative_to(ROOT));sha=hashlib.sha256(data).hexdigest()
        header=f'===== BEGIN SOURCE: {name} =====\nSHA256: {sha}\nBYTES: {len(data)}\n'.encode()
        positions.append((offset+len(header),len(data),path));footer=f'\n===== END SOURCE: {name} =====\n\n'.encode()
        content.extend([header,data,footer]);offset+=len(header)+len(data)+len(footer)
        manifest.append(dict(path=name,sha256=sha,bytes=len(data),lines=data.count(b'\n')))
    a.output.write_bytes(b''.join(content));actual=a.output.read_bytes()
    for start,size,path in positions:
        if actual[start:start+size]!=path.read_bytes():raise AssertionError('Source byte mismatch: '+str(path))
    report=dict(commit=commit,files=len(manifest),source_lines=sum(r['lines'] for r in manifest),artifact=str(a.output.resolve()),
        artifact_sha256=hashlib.sha256(actual).hexdigest(),byte_verified=True,static_local_python_imports_included=True,
        resolved_committed_renames=resolved,manifest=manifest)
    a.manifest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='manifest'},ensure_ascii=False))


if __name__=='__main__':main()
