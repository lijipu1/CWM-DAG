"""Enable only separately verified, mathematically equivalent implementations."""
from pathlib import Path
import importlib,json


def install_verified(method):
    from scripts.stage11_benchmark import ROOT,EVIDENCE,sha
    result={}
    candidates=[('fast_order','stage11_fast_order'),('travel_kernel','stage11_travel_cache')]
    if method=='VTL-Phase':
        candidates.extend((('hdv_projection','stage11_hdv_cache'),('grant_index','stage11_grant_index')))
    for name,module in candidates:
        manifest=EVIDENCE/'accelerators'/f'{name}.json'
        if not manifest.exists():continue
        proof=json.loads(manifest.read_text())
        assert proof['passed']
        source=ROOT/'scripts'/f'{module}.py'
        assert sha(source)==proof['helper_sha256']
        for rel,digest in proof.get('dependency_sha256',{}).items():assert sha(ROOT/rel)==digest
        for rel,digest in proof['equivalence_reports'].items():
            path=ROOT/rel;assert sha(path)==digest
            assert json.loads(path.read_text())['passed']
        importlib.import_module('scripts.'+module).install()
        result[name]=dict(manifest_sha256=sha(manifest),helper_sha256=sha(source))
    return result
