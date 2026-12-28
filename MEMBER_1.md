# Member 1 — Vehicle Control and PPO

| Assignment | Value |
| --- | --- |
| Member ID | `member-1` |
| Team member name | Add your name here |
| Training run | A · Emotion + fear baseline |
| Suggested branch | `member-1/control-ppo` |
| Current task | Select the first applicable unchecked item when you begin |

## Start a session

**Required environment** — Use only `carla-ppo` for all project work, including package installs, simulation, tests, training and evaluation. Never use `base` or another environment. In every new shell, run `conda activate carla-ppo` and verify `test "$CONDA_DEFAULT_ENV" = carla-ppo`. Stop if activation or verification fails. Use the same interpreter for IDEs and notebooks.

Use this guide when the user identifies themselves as Member 1 or explicitly points the agent to this file as their assignment. If the assignment is ambiguous, confirm the member number with the user. Identify the member and task ID at the start of the session. The suggested branch is a cue and can be adapted to the team’s Git workflow.

Read the contributor guide and shared plan. Work in `RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)`. [Contributor guide](AGENTS.md) · [Shared task division and interfaces](TEAM_TASK_DIVISION.md)

All four variants use the existing emotional reward and fear penalty with the same weights. Train from a fresh initialization with the shared seeds and budget. Only the vigilance (V) and location memory (M) observation slots vary across models.

Before starting a task, read the other three member guides. Check each member’s current task, recent progress, and handoff notes for related work, shared interface changes, and blockers. Coordinate any overlap with the member who owns that work. [Member 2](MEMBER_2.md) · [Member 3](MEMBER_3.md) · [Member 4](MEMBER_4.md)

## Own this work

Own `scenarios/scenario_manager.py`, the shared CARLA environment integration, vehicle control, observation encoder, common reward, PPO configuration, and training entry point. The primary files are `carla_env/carla_route_env.py`, `carla_env/state_commons.py`, `carla_env/rewards.py`, `novel_reward_shaping.py`, `config.py`, and `train.py`.

Start with `tensorboard/PPO_DDPG_finetuning/model_1000000_steps.zip` and a clear Town02 route. Use synthetic values for danger, vigilance, and memory to test the observation and action interfaces while the other modules are in development.

## Weeks 1–2 · M1-02

Build the scenario manager against Member 4’s sample configuration. Test scripted commands on an empty Town02 road. For controlled runs, disable random walkers and their destination updates. Call scenario reset, per-tick update and cleanup. Advance CARLA once per step in the environment.

Before full training, share the replay evidence for your part of the [scenario readiness checks](TEAM_TASK_DIVISION.md#scenario-readiness).

## Task checklist

- [ ] **M1-01** (W1) — Run the 1,000,000-step emotion-and-fear checkpoint on its original interface. Confirm that both reward components are logged. Record the library versions, measured steps per second, and peak GPU memory.
- [ ] **M1-02** (W1–2) — Verify scenario reset, replay and cleanup with the manager. Keep PID steering and let PPO choose target speed throughout the route. Start with 0, 12, and 25 km/h. Verify that a lower target slows the car away from traffic lights and pedestrians. Log requested speed, applied brake and throttle, and any override.
- [ ] **M1-03** (W2–3) — Expose one vehicle and route snapshot per tick. Include simulation time, ego speed, route segments, and observable traffic data. Use metres, seconds, and m/s across module boundaries.
- [ ] **M1-04** (W3–4) — Integrate the shared current-risk inputs and fixed V/M slots. Zero disabled slots. Keep `USE_NOVEL_REWARDS = True` and apply the same emotional reward (0.10) and fear penalty (0.05) to all variants. Verify the shaper resets each episode and finishing a clear route earns more than waiting indefinitely.
- [ ] **M1-05** (W3–4) — Expose variant, seed, and output directory in one training command. Smoke-test A–D through the shared entry point. Verify that a short PPO run saves and reloads successfully.
- [ ] **M1-06** (W5–7) — Train A with both V and M set to zero using the matched seeds and budget. Evaluate it on the shared held-out scenarios using Member 4’s evaluator.
- [ ] **M1-07** (W8) — Add the architecture section, baseline results, a speed trace, and the measured training-time estimate to the final report.

## Scope limits

- Leave danger and vigilance logic to Member 2, crossing and memory logic to Member 3, and evaluation metrics and run orchestration to Member 4. Implement only the environment calls needed to connect those modules.
- Keep the reward and control rules common to all variants. Keep the original checkpoint as a reproduction reference. Train A for the new experiment on the revised shared interface.
- Coordinate edits outside this role with the responsible member. Queue CARLA training on the shared GPU and use a unique output directory for each run.

## Handoff

Share a sample manager call with Members 2 and 3. Replay their scripts after reset and send Member 4 the scenario ID, seed, visit, trigger and applied controls.

Give Members 2 and 3 a sample vehicle/route snapshot and call order. Give Member 4 the training command and a sample step record with requested and applied control, base reward, emotional reward, fear penalty, and total reward. Send shared interface changes to the affected owners before integrating them.

## Update this file after every completed task

As soon as a task is verified, mark its checkbox `[x]` and append a progress entry below. Record the actual check and result, plus a commit hash, file path, or run directory if available. Update **Current task** before starting the next task or ending the session. For partial or blocked work, leave the checkbox open and record the blocker and the next action.

### Progress log

Entry format — `YYYY-MM-DD | task ID | completed, in progress, or blocked | change and verification result | evidence | next action`

<!-- Append entries here in chronological order. -->
