# CARLA PPO+BC and vigilance

This project evaluates an autonomous driving policy in CARLA. PPO learns from simulator rewards, and behaviour cloning tunes the pilot's speed decisions using scripted driving examples. The vigilance layer adds pedestrian tracking, crossing recovery and gradual speed control.

## Project layout

The implementations are under `RL-AUTONOMOUS-DRIVING-EMOTIONS/`.

| Directory | Contents |
| --- | --- |
| `ResponsibleAI-improved/` | Current PPO+BC pilot, CARLA integration, VAE encoder, training and evaluation |
| `ResponsibleAI-main (WITH EMOTION+FEAR)/` | Legacy emotion and fear implementation. Its `ppo_vigilance/` folder contains the vigilance experiments and current response checkpoint. |
| `ResponsibleAI-main (no emotions baseline)/` | Legacy baseline implementation |
| `results_ppo+bc+vigilance _model/` at the repository root | Summary and episode metrics from the 121-episode Town02 evaluation |

## CARLA and Python setup

1. Download and extract the [official CARLA 0.9.15 Linux release](https://github.com/carla-simulator/carla/releases/tag/0.9.15) to a separate simulator directory. Set `CARLA_ROOT` to its extracted root. The Python client is available as a [CPython 3.10 Linux wheel](https://pypi.org/project/carla/0.9.15/).
2. Create and activate the `carla-ppo` Conda environment with Python 3.10.22. The current configuration was used on Ubuntu 24.04 with an NVIDIA GPU and the CUDA 12.1 PyTorch wheels.

```bash
conda create -n carla-ppo python=3.10.22
conda activate carla-ppo
test "$CONDA_DEFAULT_ENV" = carla-ppo
export CARLA_ROOT="$HOME/simulators/CARLA_0.9.15"

python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1 torchvision==0.20.1
python -m pip install carla==0.9.15 stable-baselines3==2.3.2 \
  gym==0.26.2 gymnasium==0.29.1 numpy==1.26.4 pandas==2.3.3 \
  scipy==1.15.3 opencv-python==4.11.0.86 pygame==2.6.1 \
  matplotlib==3.10.9 networkx==3.4.2 pillow==12.3.0 cloudpickle==3.1.3
python -m pip check
```

The two legacy `requirements.txt` files record the older environment, including CARLA 0.9.13, Stable-Baselines3 1.6.2 and PyTorch 1.13.1. Use the setup above for the current PPO+BC and vigilance models.

## Run the current models

From the repository root, with `carla-ppo` active and `CARLA_ROOT` configured:

```bash
rl="$PWD/RL-AUTONOMOUS-DRIVING-EMOTIONS"
improved="$rl/ResponsibleAI-improved"
vigilance="$rl/ResponsibleAI-main (WITH EMOTION+FEAR)/ppo_vigilance"

(cd "$improved" && python eval.py --town Town02 --num_episodes 1)
(cd "$vigilance" && PYTHONPATH="$improved" python bc_dynamic_speed.py \
  runs/bc-anticipation-fit-20261221-104712-573235/response.zip --validation-only)
```

The pilot, response and current VAE checkpoints are included at the paths the code expects. Legacy evaluations require their matching VAE at the legacy path. The optional truck replay in `ppo_vigilance/evaluate.py` runs only when its TransFuser demo helper is available. Full run archives and the CARLA installation are distributed separately.
