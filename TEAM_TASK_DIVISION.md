# Four-person project plan for CARLA

**Project** — Defensive Vigilance and Location-Based Caution Memory  
**Duration** — Eight weeks · CARLA 0.9.15 · ResponsibleAI PPO · one shared 8 GB GPU

Each person owns one part of the system, one experimental run configuration and one section of the final report. Everyone can start on day one using small examples or saved data. Replace the member numbers with names at the first meeting.

| Member | Main responsibility | First independent test | Experiment to run | Final report section |
| --- | --- | --- | --- | --- |
| 1 | Vehicle control and PPO | Send scripted speed commands on a clear road | A · Emotion + fear baseline | Architecture and baseline performance |
| 2 | Lead braking, danger and vigilance | Replay a closing vehicle and a danger pulse | B · Emotion + fear + vigilance | Risk estimation and short-term response |
| 3 | Repeated routes, pedestrian crossings and memory | Replay visits to two lanes with one risky site | C · Emotion + fear + location memory | Spatial memory and anticipation |
| 4 | Evaluation, experiment automation and reproducibility | Recalculate metrics from saved and synthetic logs | D · Emotion + fear + vigilance + location memory | Study design, comparisons and uncertainty |

**Run ownership means responsibility for launching, checking and explaining a run.** All four configurations use the same codebase. Members 2 and 3 each implement their feature once. Member 4 enables both through configuration for D. Each person evaluates their assigned model on **both** scenarios and writes up their own findings.

**Required environment** — Use only `carla-ppo` for all project work, including package installs, simulation, tests, training and evaluation. Never use `base` or another environment. In every new shell, run `conda activate carla-ppo` and verify `test "$CONDA_DEFAULT_ENV" = carla-ppo`. Stop if activation or verification fails. Use the same interpreter for IDEs and notebooks.

## Scope and first meeting

Start from `RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)`. The research question is whether defensive vigilance and location memory improve driving beyond PPO trained with the existing emotional reward and fear penalty. Use this plan for the baseline choice and the earlier documents for the project goals and code audit. [Proposal](Defensive_Vigilance_and_Caution_Memory.pdf) · [Feasibility review](CARLA_Baseline_Feasibility.pdf)

### Shared experiment design

- **Reward** — Keep `USE_NOVEL_REWARDS = True` for every run. In `novel_reward_shaping.py`, the existing adjustment is `0.10 × emotional_reward − 0.05 × fear_penalty`. The emotional term combines calmness, restlessness, urgency, and laziness. Use the same weights and reset the reward history at each episode boundary.
- **Observations** — All models receive the same current-risk features. Reserve two policy inputs for vigilance V and upcoming location risk M. Use `(0, 0)` for A, `(V, 0)` for B, `(0, M)` for C, and `(V, M)` for D. These inputs affect the policy through observations. Keep their values out of the reward formula.
- **Training** — Reproduce the existing policy using `tensorboard/PPO_DDPG_finetuning/model_1000000_steps.zip` on its original interface. After integrating the new controls and observations, train A–D from fresh initializations with matched seeds and budgets. Use the newly trained A as the reference for every comparison.

The plan assumes the team keeps the existing PID controller for steering and lets PPO choose a target speed throughout the route. This narrows the proposal’s learned steering and speed interface. Confirm that scope with the supervisor in week 1. The existing GO/STOP rules can discard an early braking request, so the first live test must show that the car can slow down before a hazard becomes visible.

Spend the first meeting agreeing on the data fields below, naming a shared code branch, booking simulator time and choosing one short Town02 route. Each member then works on their own branch. The proposed module names below describe file ownership and can be adapted to the repository.

## Scenario development in weeks 1–2

Build two repeatable encounters in parallel. Start integration with lead braking while the crossing is being tested. The baseline redirects random walkers and counts pedestrian proximity on each qualifying frame. In controlled runs, disable random walker spawning and redirection, then score each encounter once.

| Owner | Planned files | Independent test |
| --- | --- | --- |
| [Member 1](MEMBER_1.md) | `scenarios/scenario_manager.py` | Send scripted speed changes on an empty Town02 road. Replay the route after reset. |
| [Member 2](MEMBER_2.md) | `scenarios/lead_braking.py`, `risk.py` | Script a lead car braking at a fixed point. Repeat with constant speed and check the closing gap. |
| [Member 3](MEMBER_3.md) | `scenarios/pedestrian_crossing.py` | Drive a scripted ego vehicle past a parked van. Repeat with a pedestrian emerging and with the crossing clear. |
| [Member 4](MEMBER_4.md) | `scenarios/scenario_config.json`, `metrics/near_miss.py` | Score synthetic trajectories with known outcomes, including a near conflict followed by a collision. |

Member 4 publishes a sample configuration in week 1. Include scenario ID, route, seed, visit, trigger location, initial speeds and hazard presence. Vary the lead gap and braking profile or pedestrian release time and walking speed to create easy, medium and hard trials. Pair each with a clear run. Difficulty controls the setup. The observed trajectories determine the outcome.

For the pedestrian memory test, revisit one site with a crossing, another crossing, two clear visits and a reappearance. Vary the order across test sequences and match each sequence across A–D. Compare approach speeds before visibility with those at a matched safe site. Add a vehicle cut-in only if both primary scenarios are reliable and time permits.

### How to score a near miss

Member 4 groups frames by run, episode, visit and encounter ID. At encounter end, classify a collision first. Otherwise, count one near miss if either applicable test below was met. Record remaining completed encounters as safe passages. Log clear visits, missing exposure and incomplete runs separately so stopping short cannot earn a safe passage.

- **Lead braking** — Use minimum valid time to collision (TTC) below 1.5 s for a closing vehicle on the same path. A 6 m bumper gap at 5 m/s relative closing speed gives 1.2 s. Equal-speed, receding and unrelated vehicles have no valid closing TTC.
- **Pedestrian crossing** — Compare the predicted time intervals when the car and pedestrian would occupy the same crossing area. Log minimum separation and timing. Calibrate a crossing threshold on validation examples and freeze it before held-out evaluation. Test a nearby pedestrian moving away as a negative example.

## Scenario readiness

Before launching full training, capture the following evidence for each included scenario. Use short scripted replays and PPO smoke tests during development.

- [ ] Replay the same seed and route after reset. Verify the trigger location, actor setup and timing, and check that actors from the prior run are gone.
- [ ] Run matched hazard-present and clear passes. Verify that hidden walkers and future trigger labels cannot influence policy inputs or control overrides before visibility.
- [ ] Show that a commanded speed reduction works before the trigger. Save the speed, brake, position, exposure and TTC or crossing-conflict trace.
- [ ] Replay known examples of collision, near miss and safe passage. Confirm one outcome per completed encounter, even across many frames.
- [ ] Smoke-test A–D on the same scenario schedule and verify the recorded seed, configuration, reward settings and enabled inputs.

## Member 1 — Vehicle control and PPO

**Owns** the proposed `scenarios/scenario_manager.py`, existing environment step and reset methods, observation encoder, common reward including `novel_reward_shaping.py`, PPO configuration and training entry point. Keep changes in these shared files small by calling the other members’ modules.

- Reproduce the 1,000,000-step emotion-and-fear checkpoint on the original interface. Verify that the reward shaper emits both components. Record library versions, steps per second and peak GPU memory.
- Load the shared configuration and call each scenario’s reset, per-tick update and cleanup. Keep the environment responsible for advancing CARLA once per step.
- Keep route following. Let the agent choose a target speed on every step, starting with 0, 12 and 25 km/h. Verify that a lower moving target applies enough braking. Log requests, executed controls and overrides separately.
- Add common current-risk inputs and two fixed observation slots for vigilance and memory. Use zero for disabled inputs. Test with hand-written values until the live modules are ready.
- Use a common base reward for progress, completion, collision, current risk, lane keeping and comfort. Apply the existing emotion and fear terms once per step. Check that stopping indefinitely performs worse than finishing a clear route.
- Provide a single training command that accepts the variant, seed and output directory. Train the revised A from a fresh initialization. Keep the old checkpoint as a reproduction reference.

**Done when** a scripted speed change works away from traffic lights with no pedestrian present, and a short PPO run can save, reload and finish an episode. Supply the team with a speed trace and a measured training-time estimate.

## Member 2 — Lead vehicle, current danger and vigilance

**Owns** the proposed `scenarios/lead_braking.py`, `risk.py` and `vigilance.py` modules.

- Build a repeatable lead-vehicle braking scenario. Control the initial gap, lead speed, braking position and seed. Include clear passes where the lead car maintains speed.
- Calculate time to collision (TTC) from bumper gap divided by positive closing speed for a valid same-path conflict. Test closing, equal-speed, receding and adjacent-lane examples. Use metres and seconds throughout.
- Combine observable lead and crossing conflict signals into a bounded danger score D. Supply the same current-risk features to all four models. Member 3 supplies the visible crossing signal. Use synthetic crossing values during development.
- Update vigilance once per simulation tick with `V_next = min(1, exp(-dt / tau) * V + alpha * D)`. Reset V at the start of each journey. Keep its decay state independent of the fear penalty’s rolling reward history. Plot the response to one danger pulse and two closely spaced events.
- Run B against the common test schedules. Compare B with A after an encounter and D with C to isolate the contribution of vigilance.

**Done when** the same seed reproduces the lead event, equal-speed cars produce no finite closing TTC, and V rises during danger, decays afterwards and clears on reset.

## Member 3 — Repeated routes, crossing and location memory

**Owns** the proposed `scenarios/pedestrian_crossing.py`, `route_segments.py` and `memory.py` modules.

- Build a route fixture with repeated 10 m segments, two lanes and a matched safe site. Key each segment by map, road, lane and longitudinal segment. Retrieve the highest remembered risk along the next 20–30 m of the planned route.
- Store caution M, visit count, severity and last event time. Update once per encounter using `M_next = M + eta * D * (1 - M)`. Decay once on a confirmed clear passage using `M_next = beta * M`. Retain caution when successful avoidance leaves the hazard uncertain.
- Save and restore memory within a run. Preserve M when the per-episode emotion and fear history resets. Start each independent training run and held-out test sequence with fresh memory. Test these rules with hand-written danger values.
- Script an occluded pedestrian crossing with present and absent visits. Compute a crossing conflict from projected arrival intervals only when observable. Keep hidden actor positions and future triggers out of policy inputs.
- Run C. Compare first and later visits against A, then compare D with B. Plot a segment heatmap and approach speed at risky and matched safe locations.

**Done when** the car can retrieve caution before revisiting the site, an adjacent lane stays independent, and the crossing script produces matched clear and hazard visits without revealing the pedestrian early.

## Member 4 — Evaluation and reproducible experiments

**Owns** the proposed `scenarios/scenario_config.json`, `metrics/near_miss.py`, `experiments/`, plotting modules and evaluation entry point. Each member supplies the results and plots for their area.

- Test encounter counting with synthetic logs and known IDs. Use Member 1’s fresh smoke test to verify the checkpoint path and reward configuration. The archived report in this folder references a different checkpoint, and `eval.py` uses an outdated agent label. Derive new report labels from the actual run settings.
- Prepare a common list of training, validation and held-out routes, seeds and hazard schedules. Keep route segments and their look-ahead regions separate between splits. Give all variants matched exposures.
- Build a run launcher and results checker. Start with a dummy command that writes sample rows. Record the code version, model variant, seed, scenario, route, visit, reward weights, V/M settings and checkpoint for every run. Use distinct output paths so retries preserve earlier results.
- Implement encounter-level scoring, completion checks, time and comfort metrics. Produce comparison plots with sample sizes and variability across seeds.
- Run D using both features. Combine all four result sets, compare D with A, B and C, and identify gains or trade-offs that remain uncertain.

**Done when** a second person can reproduce the summary from saved logs, collision encounters never count as near misses, and invalid route progress triggers an error.

## Shared interfaces that allow parallel work

Agree on this small contract before integration. Each member can construct their own sample records immediately. Use simulation time, metres, seconds and m/s inside modules. Convert the baseline’s km/h values at the environment boundary.

| Interface | Owner | Agreed behaviour | Stand-in for development |
| --- | --- | --- | --- |
| Vehicle and route snapshot | 1 | Tick ID, elapsed step time, ego speed, current segment, ordered segments ahead and observable traffic data | A list of 30 simulated ticks |
| Scenario controls | 2 and 3 | Each implements reset by seed, advance by tick and cleanup for their own actors. Send planned hazard labels only to the evaluator | Fixed trigger and clear-pass schedules |
| Current danger and vigilance | 2 | Return D and V in [0, 1], valid TTC where applicable and a conflict-validity flag | D sequence of 0, 0.9, 0, 0 |
| Crossing conflict and spatial memory | 3 | Return observable crossing conflict, upcoming M in [0, 1] and a known-site flag for diagnostics. Update once per event or confirmed passage | Two route keys with M of 0 and 0.8 |
| Run records and summaries | 4 | Accept step rows and encounter outcomes. Group by run, episode, visit and encounter ID. Store evaluator-only labels separately | Archived CSV plus synthetic episodes |

**Order of operations** — Read current observations, V and upcoming M. Choose and apply the action. Advance CARLA once. Compute the new danger and reward, update V and any completed encounter’s memory, then log the step. Use the updated state for the next action. Future hazard labels stay in the evaluator.

**Minimum log fields** — Include run and tick identifiers, model, seed, scenario, route, segment, visit, encounter ID, speed, distance, requested action, applied brake and throttle, override, base reward, emotional reward, fear penalty, total reward, D, V, M, TTC validity, TTC, crossing conflict, collision and termination reason. Log hazard presence, visibility and exposure separately for scoring.

## Eight-week calendar

| Week | Member 1 | Member 2 | Member 3 | Member 4 | Team checkpoint |
| --- | --- | --- | --- | --- | --- |
| 1 | Benchmark checkpoint and test empty road | Test TTC and script lead vehicle | Select crossing site and script ego vehicle | Share sample configuration and score synthetic logs | Agree on scenario inputs and encounter records |
| 2 | Connect scenario manager and check speed changes | Replay braking and constant-speed passes | Replay occluded crossing and clear passes | Verify one outcome per encounter | Replay both scenarios after reset |
| 3 | Verify shared reward and fixed input slots | Add V and reset tests | Integrate visibility and memory updates | Prepare matched splits and launcher | Run one journey with all modules connected |
| 4 | Test A and estimate total training time | Check danger timing and V traces | Verify approach memory and lane isolation | Check D on a short run and test leakage | Complete scenario readiness checks and freeze the design |
| 5 | Train A | Train B | Train C | Train D | Finish one matched seed per model and inspect learning curves |
| 6 | Repeat A and check progress | Repeat B and check persistence | Repeat C and check retrieval | Repeat D and check run coverage | Finish matched seeds and freeze weights |
| 7 | Evaluate A and chart speed | Evaluate B and chart TTC/V | Evaluate C and map M | Evaluate D and combine metrics | Run held-out sequences and check sample counts |
| 8 | Write architecture and demo controls | Write danger and vigilance results | Write memory results and demo repeat visits | Write comparisons and limitations | Cross-review, reproduce one result and rehearse the demo |

## Working together on one GPU

- **Share the GPU by run.** Rotate A, B, C and D for the same seed before starting the next seed. Use one queue and unique run directories. The run owner checks the output. Other members can work on replay tests, analysis and writing while a job runs.
- **Share integration work.** Each person connects their own module to the agreed interface. Member 1 maintains the environment calls. Member 4 maintains the run format. Rotate the weekly integration lead in member order 1 → 2 → 3 → 4, then repeat. The lead runs the shared check and assigns failures to the relevant owner.
- **Review in pairs.** Members 1 and 4 verify training and evaluation compatibility. Members 2 and 3 verify risk timing, visibility and memory updates. Swap reviewers for the final demonstration so every module has a backup presenter.
- **Handle delays with a fallback.** If a module is late, keep testing with its stand-in and label those outputs as development data. If simulator time runs short, drop the optional cut-in first. If the pedestrian scenario is still unreliable at week 4, complete the four-way lead-braking pilot and document the narrower scope.

## What the team must show

Use identical current observations, controller, reward, training budget and schedules across A–D. Only the enabled history inputs change. Use validation routes for tuning. Aim for three training seeds and 30–50 test encounters per scenario, model and condition if the measured budget permits. Report actual counts.

- **Safety** — Compare collision episodes per attempt, collisions/km, distinct non-collision near misses per encounter and minimum valid TTC. The target for D is a 20% relative reduction in both collision and near-miss rates compared with the newly trained emotion-and-fear baseline A. Report absolute changes when the baseline rate is zero.
- **Adaptation** — Freeze weights, start with empty test memory and compare first and repeat visits on held-out roads. Measure speed in the same 20 m zone before visibility or brake onset. Include clear visits, reappearance and a matched safe site.
- **Efficiency** — Check that completion falls by at most 5 percentage points and successful journey time rises by at most 10%. Report failures, hard braking per kilometre on clear visits and RMS longitudinal jerk.
- **Contribution** — Explain what B and C add individually and whether D improves on either. Report uncertainty and any missed targets. Each member brings one reproducible figure, one tested example and one limitation to the final presentation.
