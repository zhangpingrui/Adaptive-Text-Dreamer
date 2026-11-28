#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$repo_root/map_nav_src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

gpus="${GPUS:-1}"
python="${PYTHON:-python}"
if [[ ! "$gpus" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPUS must be a positive integer." >&2
    exit 2
fi
if [[ "$gpus" == 1 ]]; then
    exec "$python" -m r2r.main_nav_ATD "$@"
fi
exec "$python" -m torch.distributed.run --standalone --nproc-per-node "$gpus" --module r2r.main_nav_ATD "$@"
