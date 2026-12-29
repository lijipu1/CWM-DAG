"""Publish a complete local experiment state in one atomic rename."""
from pathlib import Path
import json,os


def write(path,value):
    path=Path(path);temporary=path.with_name('.'+path.name+'.'+str(os.getpid())+'.tmp')
    try:
        temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
