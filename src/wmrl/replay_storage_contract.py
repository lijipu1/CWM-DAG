"""Explicit, restart-stable storage metadata; no change to learning state."""

from pathlib import Path

DENSE = 'dense_raw_v1'
COMPACT = 'lossless_float32_rows_v1'
RECORDED_REPLAY_PATH = 'recorded_absolute_path_v1'


def replay_identity_inputs(spec):
    """For new segments, bind inherited recurrent addresses to signed replay bytes."""
    version = spec.get('replay_identity_contract')
    if version is None:
        return None
    if version != RECORDED_REPLAY_PATH:
        raise ValueError('Unknown recurrent replay identity contract')
    inputs = {}
    for entry in spec.get('initial_replay', []):
        path = Path(entry['path'])
        address = Path(entry.get('identity_path', path))
        if not path.is_absolute() or not address.is_absolute() or path in inputs:
            raise ValueError('Invalid or duplicate inherited replay address')
        inputs[path] = (address, entry['sha256'])
    return inputs


def replay_identity(path, checksum, inputs):
    if inputs is None:
        address = Path(path).resolve()
    else:
        path = Path(path).absolute()
        address, expected = inputs.get(path, (path, checksum))
        if expected != checksum:
            raise ValueError(f'Inherited replay hash mismatch: {path}')
    return f'{address}:{checksum}'


def resolve_history_storage(requested, previous, *, resume=False):
    """Inherit by default; change storage only in a new, audited segment."""
    old = previous.get('compact_history_replay', False)
    if type(old) is not bool or (requested is not None and type(requested) is not bool):
        raise ValueError('History storage flags must be explicit booleans')
    expected = COMPACT if old else DENSE
    if previous.get('replay_storage_contract', DENSE) != expected:
        raise ValueError('Unknown or inconsistent parent history storage contract')
    enabled = old if requested is None else requested
    if resume and enabled != old:
        raise ValueError('Storage changes require a new inherited run, not an in-place resume')
    return dict(compact_history_replay=enabled, replay_storage_contract=COMPACT if enabled else DENSE)


def resolve_replay_read_workers(requested, previous, *, resume=False):
    return _worker_count(requested, previous.get('replay_read_workers', 1), resume, 'Replay reader')


def resolve_context_write_workers(requested, previous, *, resume=False):
    return _worker_count(requested, previous.get('context_write_workers', 1), resume, 'Context writer')


def _worker_count(requested, old, resume, label):
    workers = old if requested is None else requested
    if type(old) is not int or old < 1 or type(workers) is not int or workers < 1:
        raise ValueError(f'{label} count must be a positive integer')
    if resume and workers != old:
        raise ValueError(f'Changing {label.lower()} count requires a new inherited run')
    return workers
