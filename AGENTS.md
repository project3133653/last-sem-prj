# Repository Guidelines

**Required environment** — Use only `carla-ppo` for all project work, including package installs, simulation, tests, training and evaluation. Never use `base` or another environment. In every new shell, run `conda activate carla-ppo` and verify `test "$CONDA_DEFAULT_ENV" = carla-ppo`. Stop if activation or verification fails. Use the same interpreter for IDEs and notebooks.

## Video recording

**Only record video when the user explicitly requests a recording for the current task.** Requests to show results, run a demo or watch the car drive do not authorize recording. Use a live viewer or text logs by default. Disable automatic video capture before running any script that records by default, including during tests, training and evaluation.

## Project Structure

Develop A–D in `RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)`. Read all four member guides before starting. Update your task and progress log after each verified change.

Keep emotion and fear reward shaping enabled in `novel_reward_shaping.py`. A uses current observations, B adds vigilance, C adds location memory, and D adds both.

- `train.py`, `eval.py` and `config.py` control training, evaluation and policy settings.
- `carla_env/` contains route control, sensors, observation encoding, navigation and rewards.
- `vae/log_dir/` stores camera encoder weights. `tensorboard/` contains PPO checkpoints and logs.
- `results/` and `evaluation_output/` contain archived measurements. Use a fresh output directory for each evaluation.

## Scenario Development

In weeks 1–2, Member 1 handles scenario integration, Member 2 scripts lead braking, Member 3 scripts pedestrian crossings, and Member 4 owns configuration and scoring. Verify repeatable hazard and clear passes before full training. [Team plan and readiness checks](TEAM_TASK_DIVISION.md#scenario-readiness)

## Local Development

Activate and verify the environment in both terminals. Start CARLA from the workspace root.

```bash
cd CARLA_0.9.15
./CarlaUE4.sh -quality-level=Low -RenderOffScreen
```

In the second terminal, start from the workspace root.

```bash
cd "RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)"
python eval.py --model tensorboard/PPO_DDPG_finetuning/model_1000000_steps.zip --num_episodes 1 --no_record_video --output_dir /tmp/carla-smoke-01
```

This checks the original checkpoint on port 2000. Use a fresh output directory per run. Verify the model path because `eval.py` displays an outdated label.

By default, `python train.py` resumes that checkpoint. Train revised A–D from scratch (`reload_model = ""`) with matched seeds, budgets and separate output directories.

Check older `requirements.txt` pins against CARLA 0.9.15 and Stable-Baselines3 2.3.2.

## Coding Style

Use four-space Python indentation, snake_case for functions and variables, and PascalCase for classes. Include units in names such as `gap_m` and `speed_mps`.

## Testing

Add `unittest` cases in `tests/test_*.py`. Run `python -m unittest discover -s tests`. Cover scripted replays, state resets and encounter counts. Inspect the one-episode results after integration changes.

## Commits and Pull Requests

Prefer short imperative subjects such as `Fix duplicate near-miss counts`. Describe the affected variant, link relevant issues and include verification commands. For behavioural changes, report the checkpoint, route, seed and before-and-after metrics.
