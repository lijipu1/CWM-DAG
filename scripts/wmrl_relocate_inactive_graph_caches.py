#!/usr/bin/env python3
"""Preserve inactive project caches while recovering the training home-space floor.

Only the two named completed graph caches are eligible. Copy and verify every
byte before replacing their original directories with compatibility symlinks.
No model, training input, failed experiment or cache content is discarded.
"""
from pathlib import Path
import argparse, hashlib, json, os, shutil, time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--destination', type=Path, required=True)
    ap.add_argument('--active-states', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists() or a.destination.exists():
        raise FileExistsError('Preserve previous migration evidence')
    roots = [Path('/home/abc/traffic_research/wmrl_data') / name for name in
             ('balanced_graph_reward_cache_20261115', 'hdv_graph_cache_20261115')]
    names = {'old_exploration_audit.npz', 'new_policy_selection.npz', 'new_train.npz',
             'old_exploration_selection.npz', 'old_train.npz', 'new_policy_audit.npz'}
    files = []
    for root in roots:
        if root.is_symlink() or {p.name for p in root.iterdir()} != names:
            raise ValueError('Unexpected inactive cache layout')
        if any(not p.is_file() or p.is_symlink() for p in root.iterdir()):
            raise ValueError('Only ordinary cache files may be relocated')
        files.extend(root.iterdir())
    states = {str(p.resolve()): json.loads(p.read_text()) for p in a.active_states}
    for state in states.values():
        if any(str(p).startswith(str(root) + '/') for p in state['source_sha256'] for root in roots):
            raise ValueError('Cache is a frozen input to an active experiment')
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            for fd in (proc / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if any(target.startswith(str(root) + '/') for root in roots):
                    raise RuntimeError('Cache currently open by process ' + proc.name)
        except (PermissionError, FileNotFoundError):
            continue
    a.destination.mkdir(parents=True)
    if shutil.disk_usage(a.destination).free < sum(p.stat().st_size for p in files) + 20 * 2**30:
        raise RuntimeError('Keep at least20GiB on the archive filesystem')
    result = dict(status='copying', scope=__doc__, started_at=time.time(),
                  script_sha256=digest(__file__), active_state_snapshots=states, caches=[],
                  original_absolute_read_paths_preserved=True,
                  resolved_physical_paths_changed=True, model_or_training_bytes_changed=False)
    def save():
        temporary = a.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(a.output)
    save()
    try:
        for root in roots:
            destination = (a.destination / root.name).resolve()
            destination.mkdir()
            checks = {}
            for source in sorted(root.iterdir()):
                before = source.stat()
                original = digest(source)
                shutil.copy2(source, destination / source.name)
                after = source.stat()
                if digest(destination / source.name) != original or (after.st_size, after.st_mtime_ns, after.st_ino) != (before.st_size, before.st_mtime_ns, before.st_ino):
                    raise ValueError('Source changed or copied bytes differ')
                checks[source.name] = dict(size=before.st_size, sha256=original)
            backup = root.with_name(root.name + '.relocation_verified_copy')
            if backup.exists():
                raise FileExistsError(backup)
            root.rename(backup)
            try:
                root.symlink_to(destination, target_is_directory=True)
                if any(digest(root / name) != row['sha256'] for name, row in checks.items()):
                    raise ValueError('Original compatibility path does not reproduce cache bytes')
            except BaseException:
                if root.is_symlink():
                    root.unlink()
                backup.rename(root)
                raise
            # The two independently verified copies are identical; retain the
            # archive and original-path link, releasing only the old duplicate.
            shutil.rmtree(backup)
            result['caches'].append(dict(original=str(root), archive=str(destination), files=checks))
            save()
        result.update(status='complete', finished_at=time.time(),
                      home_free_gib=shutil.disk_usage(Path.home()).free / 2**30,
                      archive_free_gib=shutil.disk_usage(a.destination).free / 2**30)
        save()
        print(json.dumps({k: v for k, v in result.items() if k not in ('active_state_snapshots', 'caches')}))
    except BaseException as error:
        result.update(status='failed', error=repr(error))
        save()
        raise


if __name__ == '__main__':
    main()
