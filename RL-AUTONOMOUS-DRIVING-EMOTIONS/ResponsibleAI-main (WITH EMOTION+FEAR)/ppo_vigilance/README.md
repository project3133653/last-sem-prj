# Model B development training

The active experiment uses fresh Stable-Baselines3 PPO weights, a fixed VAE camera encoder and PID steering. The runner imports the Town02 curriculum and A3 reward from the sibling ResponsibleAI-improved directory. The 14 traffic features end with vigilance and a zero memory slot. After each action, the environment advances once. The wrapper then sets the next vigilance to `min(1, exp(-1/15) * V + 0.8 * danger)`. Each reset clears vigilance. Reward remains base plus 0.10 times emotion minus 0.05 times fear. The wrapper checks that equality and rejects assisted controls. There is no extra vigilance reward, imitation training or TransFuser++ input.

## Revised development run on December 20

The revised run started from scratch with seed 100. The [new run folder](runs/train-B-20261220-004150-855913/) contains its plan and latest checkpoint. Monitor from a terminal with these commands.

```bash
conda activate carla-ppo && test "$CONDA_DEFAULT_ENV" = carla-ppo || exit 1
journalctl --user -fu carla-ppo-b-revised-20261220-s100 -o cat
```

Ctrl+C closes the log viewer. The background job continues. Keep the workstation awake and stay logged in. The initial signal stage has no walkers or lead car, so zero vigilance is expected. Each journal count resets per stage except the overall step count. The short runner drills end after 320 steps and can time out after passing a crossing. Use full-route evaluation to measure completion.

| Stage | Town02 | Cumulative steps |
| --- | --- | ---: |
| Signals | 70 → 11 | 40,960 |
| Lead braking and controls | 28 → 83 | 71,680 |
| Pedestrians and controls | 28 → 83 | 92,160 |
| Sudden runners and waiting walkers | 28 → 83 | 112,640 |
| Signal review | 70 → 11 | 143,360 |
| Mixed | 28 → 83 | 204,800 |

The revised profile gives PPO six features derived from the existing light phase, distance within 20 m and low speed. The simulator also supplies the distance to a roadside walker when there is no crossing conflict. This is simulated actor information. Only the occlusion replay filters pedestrian detections by camera visibility. A stationary roadside cue alone does not raise vigilance. Signal phase and roadside cues supply information to PPO without forcing a speed command. PPO entropy weight changed from 0.05 to 0.015 and GAE lambda from 0.95 to 0.98. The reward and history formula are unchanged. The longer braking and pedestrian episodes allow 1,400 steps each.

From the workspace root, inspect the plan with `./train_ppo_b.sh --profile revised --plan`. To stop the revised service use `systemctl --user stop carla-ppo-b-revised-20261220-s100`. To resume after interruption use `./train_ppo_b.sh --resume "RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)/ppo_vigilance/runs/train-B-20261220-004150-855913"`. The saved plan selects the profile automatically.

## Frozen policy evaluation

The [original evaluation](runs/eval-B-20261220-003641-220693/results.json) used deterministic actions and the same nine Town02 cases per policy, with 2,600 steps allowed per route. Both checkpoints had 102,400 training steps, seed 100 and A3 reward. The A training run resumed from an earlier checkpoint. Routes overlap training. These are development checks with one trial per case.

| Model | Routes finished | Red violations | Timeouts | Walker collisions | Clean finishes |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 7 | 6 | 0 | 2 | 1 |
| B | 0 | 0 | 7 | 2 | 0 |

B stayed stopped through green on all seven timeouts. Both models collided on the seed 84500 runner with and without a blackout. B requested full braking on the first detected conflict, 4.48 m and 4.37 m from the walker along the route. The truck replay confirmed sight, cover and reappearance at ticks 109, 136 and 152 for B. B cleared the crossing before timing out. A lacked a verified visibility sequence, so this pair cannot demonstrate an occlusion benefit.

After training finishes and port 2110 is free, rerun from the workspace root. Each evaluation creates a separate folder.

```bash
./evaluate_ppo_b.sh "RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)/ppo_vigilance/runs/train-B-20261220-004150-855913/model.zip"
```

The default reference is the original A. Use `--model-a` with a correspondingly trained revised A before attributing changes to vigilance. A formal comparison also needs fresh held-out cases and multiple seeds.

## Original December 20 run (completed)

Run these commands in a terminal. Ctrl+C exits the live log viewer while training continues. Keep the workstation awake and stay logged in.

```bash
conda activate carla-ppo && test "$CONDA_DEFAULT_ENV" = carla-ppo
cd ~/Carla-project
journalctl --user -fu carla-ppo-b-20261220-s100 -o cat
```

The run folder is [train-B-20261220-000826-922797](runs/train-B-20261220-000826-922797/). It contains the plan, an atomically replaced `latest.zip` after completed 512-step updates, and per-stage CSV logs and models. Completion writes `model.zip` in the run folder. Check the journal for the training completion line.

| Stage | Town02 route | Cumulative steps | What to look for |
| --- | --- | ---: | --- |
| Signals | 70 → 11 | 20,480 | No lead or pedestrian, so zero vigilance is expected |
| Braking | 28 → 83 | 40,960 | Lead closing, constant-speed and clear runs |
| Pedestrians | 28 → 83 | 61,440 | Visible pedestrian conflicts, clear controls and braking |
| Mixed | 28 → 83 | 102,400 | Longer routes, traffic, multiple crossings and controls |

The journal shows counts within each stage. In `steps.csv`, compare `vigilance` at the decision with `next_vigilance` after the simulated step. A positive count confirms exposure. Assess any benefit later against a matched baseline on held-out cases. This curriculum does not include the separate TransFuser++ truck demo.

## Original run recovery

To stop the background job if necessary, run `systemctl --user stop carla-ppo-b-20261220-s100`. Once it has stopped, the following command resumes the last saved optimizer update in a new output folder. The current simulator episode restarts and the episode schedule for that stage begins again. This is a recovery run, so retain its provenance when comparing seeds.

```bash
cd ~/Carla-project
./train_ppo_b.sh --resume "RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)/ppo_vigilance/runs/train-B-20261220-000826-922797"
```

## Original profile commands

Use `./train_ppo_b.sh --plan` to print settings, `./train_ppo_b.sh --check` for a disposable rollout and reload test, or `./train_ppo_b.sh --seed 100` to start from scratch after the current job finishes. The launcher activates and verifies carla-ppo. Training is headless and has no video option. CARLA uses the GPU and the small PPO network runs on CPU.

## Diagnose the revised policy

From the workspace root with port 2110 available, run the following to repeat the 14 paired replays and the fixed-observation checkpoint probes.

```bash
conda activate carla-ppo && test "$CONDA_DEFAULT_ENV" = carla-ppo || exit 1
./diagnose_ppo_b.sh "RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)/ppo_vigilance/runs/train-B-20261220-004150-855913"
```

The launcher writes a fresh diagnosis directory. The zero condition changes only the policy input. The raw history in the replay CSV continues to evolve, and results.json identifies the actual policy input. Each probabilities CSV uses the normal replay's observations. Columns give action probabilities by training stage and intervention. Only the original and zero conditions are driven live by this command. The [December 20 report](runs/diagnosis-B-20261220-092230-255298/report.md) also includes four separate drives with earlier checkpoints.

