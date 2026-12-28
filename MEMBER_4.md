# Member 4 — Evaluation, Reproducibility, and the Combined Model

| Assignment | Value |
| --- | --- |
| Member ID | `member-4` |
| Team member name | Add your name here |
| Training run | D · Emotion + fear + vigilance + location memory |
| Suggested branch | `member-4/evaluation` |
| Current task | Select the first applicable unchecked item when you begin |

## Start a session

**Required environment** — Use only `carla-ppo` for all project work, including package installs, simulation, tests, training and evaluation. Never use `base` or another environment. In every new shell, run `conda activate carla-ppo` and verify `test "$CONDA_DEFAULT_ENV" = carla-ppo`. Stop if activation or verification fails. Use the same interpreter for IDEs and notebooks.

Use this guide when the user identifies themselves as Member 4 or explicitly points the agent to this file as their assignment. If the assignment is ambiguous, confirm the member number with the user. Identify the member and task ID at the start of the session. The suggested branch is a cue and can be adapted to the team’s Git workflow.

Read the contributor guide and shared plan. Work in `RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)`. [Contributor guide](AGENTS.md) · [Shared task division and interfaces](TEAM_TASK_DIVISION.md)

All four variants use the existing emotional reward and fear penalty with the same weights. Train from a fresh initialization with the shared seeds and budget. Only the vigilance (V) and location memory (M) observation slots vary across models.

Before starting a task, read the other three member guides. Check each member’s current task, recent progress, and handoff notes for related work, shared interface changes, and blockers. Coordinate any overlap with the member who owns that work. [Member 1](MEMBER_1.md) · [Member 2](MEMBER_2.md) · [Member 3](MEMBER_3.md)

## Own this work

Own the evaluation entry point, shared run launcher and records, data splits, encounter metrics, and comparison plots. Own `scenarios/scenario_config.json` and `metrics/near_miss.py` alongside the proposed `experiments/` runner and `eval.py`.

Start in week 1 with synthetic encounter logs and a dummy run command. Use Member 1’s fresh checkpoint evaluation to test the live log format. Smoke-test D once both features pass integration tests.

## Weeks 1–2 · M4-02

Publish a sample configuration in week 1 with route, seed, visit, trigger, initial speeds, hazard presence and scenario parameters for easy, medium, hard and clear runs. Test the scorer on synthetic trajectories. Give collisions priority. Otherwise use minimum valid same-path TTC below 1.5 s for lead braking or a separately calibrated crossing-time conflict for pedestrians. Score each encounter once. Check safe passages, a pedestrian moving away, and an incomplete approach.

Before full training, share the replay evidence for your part of the [scenario readiness checks](TEAM_TASK_DIVISION.md#scenario-readiness).

## Task checklist

- [ ] **M4-01** (W1) — Check the reported checkpoint against `tensorboard/PPO_DDPG_finetuning/model_1000000_steps.zip` for the reproduction run. The archived report references a different checkpoint, and `eval.py` hard-codes an outdated agent label. Derive labels from actual run metadata. Use synthetic records with encounter IDs to verify that multi-frame events count once and collisions are excluded from near misses.
- [ ] **M4-02** (W1–2) — Share the scenario configuration and check scoring against known trajectories. Define sample step and encounter records, including model, seed, scenario, route, visit, encounter ID, requested and executed controls, feature values, base reward, emotional reward, fear penalty, total reward, collision, and termination. Keep evaluator-only hazard labels out of the policy feed.
- [ ] **M4-03** (W2–3) — Prepare matched training, validation, and held-out routes, seeds, and hazard schedules with Members 2 and 3. Keep route segments and their look-ahead regions separate between splits.
- [ ] **M4-04** (W2–4) — Build one launcher and evaluator for A–D. Record code version, checkpoint, V/M settings, and unique output directory. Verify that every run enables the same emotion and fear terms. Flag missing reward components. Test collision and near-miss rates, valid TTC, completion, approach speed, journey time, and comfort with known inputs.
- [ ] **M4-05** (W4–6) — Smoke-test D with Member 1. After integration, train D from a fresh initialization with V and M enabled using the shared budget and matched seeds.
- [ ] **M4-06** (W7) — Evaluate frozen D weights on held-out scenarios with fresh memory for each test sequence. Combine A–D logs and report sample sizes, variability, and any missing runs.
- [ ] **M4-07** (W8) — Write the comparison, reproducibility details, and limitations. Have another member regenerate one summary from the saved records.

## Scope limits

- Leave vigilance and location memory implementations to Members 2 and 3 and environment integration and PPO configuration to Member 1. D uses those shared modules through configuration.
- Use validation routes for tuning. Use the same approved definitions and denominators for every variant, and keep development fixtures out of the final results.
- Coordinate edits outside this role with the responsible member. Queue CARLA training on the shared GPU and use a unique output directory for each run.

## Handoff

Give Member 1 a runnable example configuration and Members 2 and 3 the trajectory fields and expected outcomes. Freeze the crossing threshold on validation data before held-out evaluation.

Share sample logs and the evaluation command early. Give each run owner the required settings and output fields. Ask the matching module owner to investigate discrepancies before changing shared scoring or scenario assumptions.

## Update this file after every completed task

As soon as a task is verified, mark its checkbox `[x]` and append a progress entry below. Record the actual check and result, plus a commit hash, file path, or run directory if available. Update **Current task** before starting the next task or ending the session. For partial or blocked work, leave the checkbox open and record the blocker and the next action.

### Progress log

Entry format — `YYYY-MM-DD | task ID | completed, in progress, or blocked | change and verification result | evidence | next action`

<!-- Append entries here in chronological order. -->
