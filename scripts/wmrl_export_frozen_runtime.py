#!/usr/bin/env python3
"""Export complete hash-verified Python sources of frozen active experiments."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.wmrl_export_source import dependencies


def source_root(path):
    for parent in path.parents:
        if parent.name in ('src','scripts','tests') and (parent.parent/'src/wmrl').is_dir() and (parent.parent/'.git').exists():
            return parent.parent
    raise ValueError('No project source root for '+str(path))


def complete_sources(sources):
    """Resolve each version's imports within that same actual worktree.

    New dependency hashes are export-time checks, not retroactive run hashes.
    Require their bytes to match the worktree's committed version; retain both
    versions when different frozen experiments import the same relative path.
    """
    extra={};pending=list(sources);commits={}
    while pending:
        path=pending.pop();root=source_root(path)
        if root not in commits:
            commits[root]=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        for dependency in dependencies(path,root)-sources.keys():
            data=dependency.read_bytes();relative=dependency.relative_to(root).as_posix()
            committed=subprocess.check_output(['git','show',commits[root]+':'+relative],cwd=root)
            if data!=committed:raise ValueError('Uncommitted runtime dependency: '+str(dependency))
            digest=hashlib.sha256(data).hexdigest();sources[dependency]=digest;pending.append(dependency)
            extra[str(dependency)]=dict(sha256=digest,worktree=str(root),commit=commits[root],
                verification='export-time bytes equal committed worktree; not an original runtime hash')
    return extra


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--states',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,required=True)
    a=ap.parse_args();sources={};states={}
    for state_path in a.states:
        state=json.loads(state_path.read_text());states[str(state_path.resolve())]=state['status']
        for name,digest in state['source_sha256'].items():
            path=Path(name)
            if path.suffix!='.py':continue
            if not path.is_absolute():raise ValueError('Expected absolute frozen source path')
            if path in sources and sources[path]!=digest:raise ValueError('Conflicting frozen source versions')
            sources[path]=digest
    dependency_checks=complete_sources(sources)
    content=[('本轮实际运行版本：完整训练与推理源码\n'
        '以下每节直接复制冻结工作树中的完整Python文件，保留不同实验版本，不只是路径清单。\n'
        '静态本地依赖也按各自工作树完整复制；新增依赖哈希是导出时核对，不冒充原运行时哈希。\n'
        '状态仅为导出时快照；源码存在不代表实验通过。权重和回放不属于源码。\n\n').encode()]
    offsets=[];records=[];offset=len(content[0])
    for path,digest in sorted(sources.items()):
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Frozen runtime source changed: '+str(path))
        header=f'===== BEGIN ACTUAL SOURCE: {path} =====\nSHA256: {digest}\nBYTES: {len(data)}\n'.encode()
        footer=f'\n===== END ACTUAL SOURCE: {path} =====\n\n'.encode()
        offsets.append((offset+len(header),len(data),path));offset+=len(header)+len(data)+len(footer)
        content.extend([header,data,footer]);records.append(dict(path=str(path),sha256=digest,bytes=len(data),lines=data.count(b'\n')))
    a.output.write_bytes(b''.join(content));actual=a.output.read_bytes()
    for begin,size,path in offsets:
        if actual[begin:begin+size]!=path.read_bytes():raise ValueError('Export byte mismatch')
    result=dict(states_at_export=states,files=len(records),source_lines=sum(r['lines'] for r in records),
        artifact=str(a.output.resolve()),artifact_sha256=hashlib.sha256(actual).hexdigest(),byte_verified=True,
        static_local_python_imports_included=True,export_time_dependency_checks=dependency_checks,manifest=records)
    a.manifest.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('manifest','export_time_dependency_checks')},ensure_ascii=False))


if __name__=='__main__':main()
