"""Explicit paired validation wrapper; not used in the official queue."""
from pathlib import Path
import runpy,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.stage11_resources import protect_worker
protect_worker()
from scripts.stage11_hdv_cache import install
install()
script=sys.argv[1];sys.argv=sys.argv[1:]
runpy.run_path(script,run_name='__main__')
