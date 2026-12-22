#!/usr/bin/env bash
set -eo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate carla-ppo
test "$CONDA_DEFAULT_ENV" = carla-ppo || exit 1
cd -- "$(dirname -- "$0")"
exec python -u curriculum.py "$@"

