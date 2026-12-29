#!/bin/bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$repo"
common=$(git rev-parse --path-format=absolute --git-common-dir)
[[ "$common" == "$repo/.git" ]]
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$repo/.runtime_tmp" XDG_CACHE_HOME="$repo/.runtime_tmp/cache"
exec bwrap --die-with-parent --ro-bind / / --bind "$repo" "$repo" --bind "$repo/.runtime_tmp" /tmp --dev-bind /dev /dev --proc /proc --chdir "$repo" /home/abc/.venvs/v348-wmrl-cuda/bin/python "$@"
