# Learning how to respond when a pedestrian warning disappears

The default evaluation policy remains the roadside-aware PPO+BC reference.
The earlier demonstration-based [memory pilot](MEMORY_PILOT.md) is a separate
experiment. This experiment trains a small additional policy with PPO on live
CARLA interactions. It reads no demonstrations, no teacher outputs and no
fitted memory columns. Both trained policies inherit the same fixed PPO+BC
driver. Its earlier imitation training is part of the starting point.

## Reproduce a pair

In the improved folder with `carla-ppo` active, run

```bash
python -u train_vigilance.py --steps 8192 --seed 91000 --port 2050
python -u eval_vigilance.py PAIR_DIRECTORY --port 2050
python -u eval_vigilance.py PAIR_DIRECTORY --count 1 --cases blackout --gui --port 2050
```

Replace PAIR_DIRECTORY with the printed folder containing control/ and
shaped/. Steps are per condition, in multiples of 512. The two model.zip
files contain the additional PPO policy. Use eval_vigilance.py to combine
them with the frozen reference. The independent full PPO curriculum and
ordinary eval.py have no new speed overrides.

## What is learned

* Baseline runs the original PPO+BC speed policy. Steering stays PID.
* Control gets the same decaying observation as the shaped agent and trains
  with the existing A3 reward including emotion and fear.
* Shaped uses that same setup plus the vigilance term. Compare shaped with
  control to estimate the added reward's contribution. Comparing either
  with the original alone also includes training and architecture changes.

A visible crossing conflict stores the mean of the existing urgency and
fear scores, plus the observed route position. When the conflict disappears,
the retained value decays exponentially with a one-second time constant.
Reacquiring the conflict suppresses the missing-warning response. Passing
the last observed position, falling below 0.01, or resetting the episode
clears it. This estimate can also activate when a pedestrian safely leaves
the road. No future movement, synthetic dropout flag, scenario label or
unobserved walker position enters the policy or this reward.

A common positive temperature factor 1 + 40 V softens the frozen actor's
logits for exploration while preserving their ranking. A zero-initialized
three-action linear correction learns from PPO returns. Its four inputs
are V, a constant, current normalized speed and normalized remaining distance,
all multiplied by V. Twelve trainable actor weights can favor any action.
A separate two-layer critic learns state values. With V zero the reference
decision is recovered exactly. This is a designed temporal state with a
learned response. Neither the decay equation nor the perception system
is learned.

For a decision with unresolved vigilance V, use measured speed v in m/s
after the action and distance d from the remembered point. The pilot uses

```
stopping_m = 0.5 v + v² / 4
exposure = clip(stopping_m / max(1, d - 3) - 1, 0, 3)
adjustment = V × (0.10 × W_LAZINESS × laziness - exposure)
shaped_reward = A3_reward + weight × adjustment
```

This reduces the emotional penalty for waiting and penalizes excessive
stopping distance under uncertainty. The original time and progress costs
remain active. A reward cannot instruct a deployed feedforward policy
about the past, so both branches also receive the history signal at inference.
All evaluation uses identical A3 scoring and frozen weights.

## Pilot design and limitations

CARLA 0.9.15, Town02 route 28 → 83. Training samples from earlier sections
of this route with varied sides, speeds, release distances, warning outages
and retreating pedestrians. An encounter ends on collision, departure,
310 steps or passing 5 m beyond the site. No completion bonus is added for
the local boundary. Matched seeds generate the same scenario sequence
up to the shorter run's final episode. The two policies can consume
different numbers of encounters during the same step budget.

The development check uses seeds 84500–84503 and four later crossing
locations previously used in the memory pilot. They are distinct from
the new training locations. This is a single paired training trajectory
on a familiar route. The evaluation uses four situations per layout.

| Condition | Observation supplied to all arms |
| --- | --- |
| Track loss | Suppress structured pedestrian data after two conflict detections for up to 15 ticks. Keep RGB. |
| Blackout | Same interruption and replace dashboard RGB with a black frame. The chase camera stays live. |
| Retreat | Same blackout, walker reverses after four movement ticks. |
| Intact | Walker continues and the sensors stay live. |

At 15 Hz the interruption lasts up to one second. A collision can end
it sooner. These are simulated sensor interruptions. Physical van occlusion
and ordinary camera detection errors still need separate validation.
The two loss conditions share layouts. They are not eight independent sites.

Use `python audit_vigilance.py PAIR_DIRECTORY EVAL_DIRECTORY` to replay
the emotional state from the saved measurements, check the reward terms
and compare layout parameters. The policy receives no saved decisions.

## Development results

The [8,192-step pair](runs/vigilance-rl-20261218-002450-251346/plan.json)
used seed 91000. In the [first evaluation](runs/eval-vigilance-20261218-002801-903230/summary.json)
both the reference and the observation-only control cleared two of four
interrupted crossings in each sensor condition. The reward-trained policy
cleared four of four in each. Its median minimum estimated clearances
were only 0.037 m on track loss and 0.001 m on camera blackout. This
prompted an equal continuation for both branches. The second evaluation
is a development retest rather than a blind test.

```bash
python -u train_vigilance.py --continue-pair runs/vigilance-rl-20261218-002450-251346 --steps 8192 --seed 92000 --port 2060
```

Both branches continued with seed 92000 and their own saved policy,
value network and optimizer. The [second pair](runs/vigilance-rl-20261218-002854-791671/plan.json)
contains 16,384 additional PPO steps per arm relative to the common driver.
The original 102,400 steps and earlier BC updates are shared pretraining.

[Compare all three policies during a simulated blackout](runs/eval-vigilance-20261218-003247-525118/blackout-comparison.mp4)
on seed 84500. This additional video replay is excluded from the scores.
The chase camera is external. The onboard camera receives black pixels
during the gap. At the first missing frame the unmodified PPO+BC reference
requested GO, the control requested SLOW and the shaped model requested STOP.
The latter passed with about 0.30 m estimated clearance. The control had
a zero planar estimate without a collision event. Neither is a generous
margin. The measurements are simulator diagnostics.

To see this example live, use

```bash
python -u eval_vigilance.py runs/vigilance-rl-20261218-002854-791671 --count 1 --cases blackout --gui
```

## Results after 16,384 steps per branch

[All 48 encounter windows](runs/eval-vigilance-20261218-003224-892527/results.json) and
[aggregated metrics](runs/eval-vigilance-20261218-003224-892527/summary.json) include four layouts per
condition. The audit checked all 9,508 decisions for matching layouts,
reward arithmetic, reset and update timing, direct control and lack of
action overrides. A pass requires moving past the test site within the
window. Gaps are medians of minimum planar body clearance across all four
attempts, including collisions. Times are medians among passages.

| Measure | Frozen PPO+BC | History control | History with reward |
| --- | ---: | ---: | ---: |
| Track loss passes | 2/4 | 3/4 | 4/4 |
| Track loss gap (m) | 0.000 | 0.126 | 0.614 |
| Camera blackout passes | 2/4 | 3/4 | 4/4 |
| Camera blackout gap (m) | 0.000 | 0.092 | 0.614 |
| Retreat passes | 4/4 | 4/4 | 4/4 |
| Retreat passage (s) | 12.500 | 12.967 | 13.500 |
| Intact passes | 4/4 | 4/4 | 4/4 |
| Intact passage (s) | 14.633 | 14.633 | 14.633 |

The shaped model requested STOP at the first missing frame in all 12
interrupted cases, including every retreat. The median extra time in
retreat cases was 0.53 s over the matched control, 1 s over the original.
Minimum estimated clearance in the blackout cases was only 0.27 m.
The response is conservative and does not establish intention recognition.

The main comparison for the added reward is the final two columns.
The BC initialization is shared and frozen. No demonstration or teacher
labels were added for the new policy. A gain versus the original alone
could be due to the extra training or inputs. These results also cannot
attribute an independent effect to the original emotion and fear components.
A claim independent of BC would require a second matched pair initialized
without BC. Use multiple independent seeds, new routes, actual visibility
occlusion, varied gap lengths and negative controls before making a
generalization claim.
