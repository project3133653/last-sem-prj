#!/usr/bin/env bash
set -eo pipefail
if ! command -v conda >/dev/null; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
eval "$(conda shell.bash hook)"
conda activate carla-ppo
test "$CONDA_DEFAULT_ENV" = carla-ppo
cd "$(dirname "$(realpath "$0")")"
export PYTHONDONTWRITEBYTECODE=1 PYGAME_HIDE_SUPPORT_PROMPT=1
if [[ ! -f local/ready || ! -f local/pretrained_models/all_towns/model_0030_0.pth ||
      ! -f local/pretrained_models/all_towns/config.json || ! -f local/team_code/sensor_agent.py ||
      ! -d local/packages/timm ]]; then
    python prepare.py
    touch local/ready
fi
carla_root="${CARLA_ROOT:-$PWD/../../../CARLA_0.9.15}"
export PYTHONPATH="$PWD/local/packages:$PWD/local/team_code:$carla_root/PythonAPI/carla"
exec python -u drive.py "$@"
