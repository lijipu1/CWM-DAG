"""Paired diagnostic only; the official queue does not use this wrapper."""
from pathlib import Path
import runpy,sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker
protect_worker()
from scripts.stage11_fast_order import install as order
from scripts.stage11_travel_cache import install
order();kernel=install()
script=sys.argv[1];sys.argv=sys.argv[1:]
try:runpy.run_path(script,run_name='__main__')
finally:print(json.dumps(dict(travel_cache=kernel.counts,cached_bytes=kernel.cached_bytes())),flush=True)
