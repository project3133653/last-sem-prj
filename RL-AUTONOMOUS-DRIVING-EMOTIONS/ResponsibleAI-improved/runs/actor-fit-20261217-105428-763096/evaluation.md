# A3 unassisted evaluation · Town02

The updated speed actor finished **15 of 15 matched episodes** and **5 of 5 second-route episodes** without recorded collisions, red-light violations, lead near misses or timeouts. These are development checks on scripted scenarios. Several fixed trials have identical trajectories.

| Evaluation | Original A2 clean finishes | Updated clean finishes |
| --- | ---: | ---: |
| 28 → 83, seeds 200–202 | [2/3](../eval-A-mixed-20261217-104159-519050/results.json) | [3/3](../eval-A-mixed-20261217-105445-048313/results.json) |
| 28 → 83, seeds 42000–42011 | [9/12](../eval-A-mixed-20261217-103801-437725/results.json) | [12/12](../eval-A-mixed-20261217-105542-760506/results.json) |
| 0 → 72, seeds 61000–61004 | No matched reference | [5/5](../eval-A-mixed-20261217-105949-145013/results.json) |

A clean finish requires reaching the route end without a recorded red-light violation. Collision and off-route events terminate the episode. The matched sets previously had three walker collisions and one timeout in 25-vehicle traffic. The second route used two crossing sites per crossing episode with varied locations, walker speeds and trigger distances. Traffic and pedestrian scenarios ran in separate episodes.

## What changed

- CARLA now acknowledges each ego control before the environment advances one tick. [Timing-only retest](../eval-A-mixed-20261217-105005-961900/results.json) with the original weights still collided on seed 202.
- [Actor fine-tuning](fit.json) used 7,288 scripted demonstration steps on seeds 5100–5104 plus randomized traffic states. Only the speed actor changed during 35 supervised epochs. The [original PPO checkpoint](../curriculum-A-20261217-101058-467140/model.zip) and its critic are preserved. [The updated checkpoint](model.zip) uses the same observation interface, including simulator-derived traffic features, and PID steering.
- A3 penalizes throttle toward a detected walker within 15 m and retains emotion and fear weights. Training now varies crossing conditions by default. No additional PPO updates were run, so the results do not isolate the new reward's effect. The new score differs from A2 and raw returns are excluded from the comparison.

## Braking and speed

![Third pedestrian encounter at seed 42002](braking-comparison.png)

Across 13 encounters the car stopped 10.54–13.56 m from the pedestrian, measured from the ego centre at the first stop decision. It held below 0.2 m/s for 38–44 ticks, made zero target changes during each detected conflict and resumed above 1 m/s afterward. The legacy under-10-m counter reads zero because it excludes early stops. The [verified episode log](verified-episodes.json) tracks these stops separately from decision frames, including for the two fixed runs that preceded the extra reporting fields.

On the two clear episodes of the 12-case set, average speed including waits rose from 9.3 to 9.7 km/h. Moving speed above the 0.2 m/s threshold fell from 19.3 to 18.8 km/h. The full-brake STOP action still produces abrupt deceleration. The next comfort test should measure peak deceleration and jerk alongside collision rates.

## Verification

All 28,140 ticks had contiguous frame numbers within each episode, no speed assistance or overrides, matching throttle and brake within 0.001, and consistent emotional and fear reward arithmetic. All 30 unit tests passed in carla-ppo. The simulations ran headlessly using CARLA 0.9.15 at 15 Hz. These structured observations and repeated scripted hazards limit generalization claims.

To watch seed 202 from the improved project in carla-ppo, run

```bash
python eval.py --model runs/actor-fit-20261217-105428-763096/model.zip --route 28 83 --scenario crossing --crossings 3 --seed 202 --gui
```
