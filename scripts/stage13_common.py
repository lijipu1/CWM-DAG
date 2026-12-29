"""Stage 13 paths, immutable input access, and process admission."""
from pathlib import Path
from contextlib import contextmanager
import os, sys, json, hashlib, time, fcntl, shutil, gc

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / 'cp-dag-reciprocal-llm-20261125'
OUT = ROOT / 'outputs/stage13_trc'
EVIDENCE = ROOT / 'stage13_evidence'
SCRATCH = Path('/tmp/stage13_work')
PYTHON = '/home/abc/.venvs/v348-wmrl-cuda/bin/python'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOURCE / '.runtime_tmp/stage9_deps'))
from scripts.stage11_resources import protect_worker, worker_environment, wait_for_memory, available_memory_kb

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def environment(device=None):
    os.environ.update(worker_environment(device))
    os.environ.update(JAX_PLATFORMS='cpu' if device is None else 'cuda',
        TMPDIR=str(OUT/'tmp'), XDG_CACHE_HOME=str(OUT/'cache'),
        MPLCONFIGDIR=str(OUT/'mpl'), NUMEXPR_NUM_THREADS='1')
    for p in (OUT/'tmp', OUT/'cache', SCRATCH): p.mkdir(parents=True, exist_ok=True)
    protect_worker()
    assert Path('/proc/self/oom_score_adj').read_text().strip() == '800'

def memory_gate():
    wait_for_memory()
    while available_memory_kb() < 48 * 1024**2: time.sleep(2)

@contextmanager
def admission(device=None):
    """Eight ordinary workers, two accelerator workers, one per physical device."""
    slots = OUT/'resource_locks'; slots.mkdir(parents=True, exist_ok=True)
    names = [f'cpu_{i}' for i in range(8)] if device is None else [f'device_{device}']
    if device is not None and device not in (1, 2): raise ValueError('Only assigned devices 1 and 2')
    handle = None
    while handle is None:
        memory_gate()
        for name in names:
            f = (slots/name).open('a')
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); handle = f; break
            except BlockingIOError: f.close()
        if handle is None: time.sleep(1)
    try: yield
    finally: fcntl.flock(handle, fcntl.LOCK_UN); handle.close()

@contextmanager
def episode_scratch(path):
    """Stage 12 episode_scratch cleanup contract with the Stage 13 prefix."""
    # The original helper asserts the Stage 12 prefix. Keep its cleanup
    # semantics here without changing or writing that frozen module.
    path = Path(path); assert path.parent == SCRATCH
    try: yield path
    finally: shutil.rmtree(path, ignore_errors=True); gc.collect()

def protect_inputs():
    """Reject writes through historical paths as well as local frozen inputs."""
    protected = [SOURCE.resolve()] + [(ROOT/p).resolve() for p in
        ('data', '.runtime_tmp', 'stage8_evidence', 'stage9_evidence', 'stage10_evidence', 'stage11_evidence', 'stage12_evidence',
         'outputs/stage8_official_validation', 'outputs/stage12_trc_final', 'outputs/stage2_scorer')]
    def forbidden(p):
        if not isinstance(p, (str, bytes, os.PathLike)): return False
        path = Path(os.fsdecode(p)).resolve()
        return any(path == base or path.is_relative_to(base) for base in protected)
    def hook(event, args):
        if event == 'open':
            p, mode, flags = args
            if ((isinstance(mode, str) and any(c in mode for c in 'wax+')) or
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)):
                if forbidden(p): raise PermissionError('Historical input write prohibited: ' + str(p))
        elif event in ('os.remove','os.rmdir','os.mkdir','os.chmod','os.rename','os.symlink','os.link'):
            for p in args[:2]:
                if forbidden(p): raise PermissionError('Historical input mutation prohibited: ' + str(p))
    sys.addaudithook(hook)

def case_name(case): return 'f%d_p%g_s%d' % tuple(case)
