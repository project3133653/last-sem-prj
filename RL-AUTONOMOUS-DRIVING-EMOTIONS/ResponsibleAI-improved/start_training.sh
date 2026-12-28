#!/usr/bin/env bash
set -eo pipefail
if ! command -v conda >/dev/null; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
eval "$(conda shell.bash hook)"
conda activate carla-ppo
test "$CONDA_DEFAULT_ENV" = carla-ppo || exit 1
cd -- "$(dirname -- "$0")"
exec python -u curriculum.py "$@"
