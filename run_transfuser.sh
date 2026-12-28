#!/usr/bin/env bash
set -eo pipefail
exec "$(dirname "$(realpath "$0")")/RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)/transfuser_demo/run.sh" "$@"
