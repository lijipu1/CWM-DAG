"""Losslessly compress closed native position logs, verifying original bytes."""
from pathlib import Path
import sys,gzip,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.stage13_common import *

def compact():
    audit_path=OUT/'fcd_compression_audit.json'
    with (OUT/'fcd_compression.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        audit=json.loads(audit_path.read_text()) if audit_path.exists() else dict(files={})
        for path in OUT.glob('*/*/*/pair/controlled/fcd.xml'):
            episode=path.parents[2]
            if not (episode/'complete.json').exists():continue
            memory_gate();before=sha(path);relative=str(path.relative_to(episode))
            proof=json.loads((episode/'copy_verification.json').read_text())
            assert proof['sha256'][relative]==before
            target=Path(str(path)+'.gz');temporary=Path(str(target)+'.tmp')
            with path.open('rb') as source,gzip.open(temporary,'wb',compresslevel=6) as dest:
                shutil.copyfileobj(source,dest,1024*1024)
            h=hashlib.sha256()
            with gzip.open(temporary,'rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            assert h.hexdigest()==before
            original_bytes=path.stat().st_size;temporary.replace(target)
            audit['files'][str(path.relative_to(ROOT))]=dict(original_sha256=before,compressed_sha256=sha(target),
                original_bytes=original_bytes,compressed_bytes=target.stat().st_size,verified_decompression=True)
            write(audit_path,audit)
            path.unlink()
        audit['saved_bytes']=sum(r['original_bytes']-r['compressed_bytes'] for r in audit['files'].values())
        audit['complete']=True;write(audit_path,audit)
    return audit

def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args();environment();protect_inputs()
    jobs=json.loads((EVIDENCE/'protocol.json').read_text())['jobs']
    while True:
        result=compact();print(json.dumps(dict(files=len(result['files']),saved_bytes=result['saved_bytes'])),flush=True)
        all_done=all((OUT/j['group']/case_name(j['case'])/j['method']/'complete.json').exists() for j in jobs)
        if all_done:
            write(EVIDENCE/'lossless_storage_verification.json',dict(passed=True,complete=True,
                files=len(result['files']),saved_bytes=result['saved_bytes'],original_bytes_preserved=True,
                original_copy_hashes_unchanged=True,audit_path=str((OUT/'fcd_compression_audit.json').relative_to(ROOT)),
                audit_sha256=sha(OUT/'fcd_compression_audit.json'),source_sha256=sha(__file__)))
        if not a.watch or all_done:break
        time.sleep(30)

if __name__=='__main__':main()
