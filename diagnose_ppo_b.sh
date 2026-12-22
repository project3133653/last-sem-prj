#!/usr/bin/env bash
set -eo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate carla-ppo
test "$CONDA_DEFAULT_ENV" = carla-ppo
cd "$(dirname "$(realpath "$0")")/RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)/ppo_vigilance"
export PYTHONPATH="$PWD/../../ResponsibleAI-improved"
export PYTHONDONTWRITEBYTECODE=1 PYGAME_HIDE_SUPPORT_PROMPT=1
exec python -u diagnose.py "$@"
