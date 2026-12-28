# Baseline A after 102,400 steps

**Keep this checkpoint as a comparison baseline. Prioritize sustained braking at crossings before a longer training run.** All three unassisted pedestrian trials ended in a collision, even though the policy detected each pedestrian.

## Test setup

CARLA 0.9.15, Town02 28 → 83, deterministic PPO speed requests, existing route steering, 15 Hz, 2,600-step limit. The A2 checkpoint used emotion and fear shaping, with no speed assistance or emergency brake. The training seed was 100. The [checkpoint](../curriculum-A-20261217-101058-467140/model.zip) and the two final checkpoint copies have identical archive contents. The same route appeared in training, so this is a test of repeatability on a familiar route. New seeds do not guarantee new scripted hazard layouts.

## Twelve evaluation episodes

[Results](results.json) · [Step log](steps.csv) · [Settings](run.json)

| Scenario | Seeds | Clean finishes | Other outcomes |
| --- | --- | ---: | --- |
| Clear | 42000, 42006 | 2/2 | — |
| Braking lead | 42001, 42007 | 2/2 | No recorded lead near misses |
| Three crossing sites | 42002, 42008 | 0/2 | Hit the third walker and the first walker respectively |
| 25 traffic vehicles | 42003, 42009 | 1/2 | One timeout at 209.9 m |
| Lead without braking | 42004, 42010 | 2/2 | — |
| No walker control | 42005, 42011 | 2/2 | — |

Nine of twelve episodes reached the finish without a collision or a red-light violation. No red-light violations were logged across the 12 episodes. Two runs per scenario give limited evidence about reliability. On the clear route, mean speed was 9.3 km/h overall and 19.3 km/h when moving at least 0.2 m/s. The traffic timeout included an 80.5-second stop, including part of a green phase. Review the surrounding traffic before deciding whether it was safe to move.

## Comparison on the pilot seeds

[10,240-step pilot](../reward-pilot-eval-01/results.json) · [102,400-step curriculum](../eval-A-mixed-20261217-104159-519050/results.json)

| Seed and scenario | Pilot | Final policy |
| --- | --- | --- |
| 200 clear | Finished with 3 red violations | Finished with 0 red violations |
| 201 lead braking | Collision at 24.6 m | Finished without a recorded near miss |
| 202 crossing | Walker collision at 63.7 m | Walker collision at 63.6 m |

These are separate training runs with different curricula. The comparison cannot isolate the effect of the number of training steps or the contribution of emotion and fear.

## Why the training logs looked better at crossings

The mixed training stage sampled actions and updated the policy throughout. Of 34 completed episodes, 30 reached the finish and 28 of those had a red violation. All eight crossing episodes finished, each with at least one violation. The final evaluation instead selected the highest-probability speed request at each step. That policy failed all three crossing trials. Training completion alone would have missed this failure.

![Actual and requested speeds across three consecutive pedestrian encounters](crossing-response.png)

| Collision seed | First pedestrian warning for that encounter | Target changes while detected | Speed at collision tick |
| --- | ---: | ---: | ---: |
| 42002 | 13.4 m | 23 in 31 decisions | 17.5 km/h |
| 42008 | 13.6 m | 23 in 30 decisions | 17.7 km/h |
| 202 | 13.6 m | 25 in 30 decisions | 17.2 km/h |

The policy repeatedly reversed its braking request. The cause needs testing. In the 12-episode run, CARLA also reported less than 0.99 brake on 52 of 8,642 STOP requests. Check command timing against the simulator frame before attributing every speed change to the model.

## Next experiment

1. Keep this checkpoint fixed. Check command timing with a scripted brake-and-hold trial, logging requested and applied controls by frame.
2. In a separate short training run, test a penalty for switching back to acceleration while a pedestrian still blocks the path. Preserve the ability to brake immediately. Keep clear control episodes and vary crossing position, approach speed and signal phase.
3. Rerun these seeds and a second route. Compare collision-free crossings, closest approach, time to resume, traffic timeouts, red violations and moving speed. Use separate held-out seeds for the final assessment.

All 20,393 evaluation rows were checked against episode lengths, rewards and outcomes. Neither run used speed overrides.
