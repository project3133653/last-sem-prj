# Sudden pedestrian evaluation

The [trained checkpoint](model.zip) uses a repaired conflict detector and learns to reduce speed around a person near the lane. All tests ran in CARLA 0.9.15 with deterministic policy decisions, no speed assistance and no emergency override. Steering remains PID-controlled.

## Matched crossing trials

Town02, route 28 → 83, seeds 72000–72015, one dash per episode, 15 Hz. The 240-tick windows isolate one crossing. A pass requires driving more than 5 m beyond the crossing without collision. Successful passes reached the time limit before the end of the route, so the simulator labels those episodes as timeouts. The paired sites, sides, distance triggers and speed settings match across all four versions.

| Run | Passed | Collisions | Median speed at trigger | Minimum estimated gap | Median estimated gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original actor and detector](../eval-A-dash-20261217-112644-829091/results.json) | 15/16 | 1 | 22.75 km/h | 0.00 m | 1.20 m |
| [Original actor with detector fix](../eval-A-dash-20261217-112818-909725/results.json) | 16/16 | 0 | 22.75 km/h | 0.00 m | 1.55 m |
| [Trained actor without roadside distance](../eval-A-dash-20261217-113409-790104/results.json) | 16/16 | 0 | 22.75 km/h | 0.00 m | 1.55 m |
| [Trained actor with roadside distance](../eval-A-dash-20261217-113514-603895/results.json) | 16/16 | 0 | 10.89 km/h | 1.21 m | 2.46 m |

[Paired data](dash-comparison.csv) · [Fit metadata](fit.json)

The original actor applied the brake on the first decision containing a warning. A fast walker could travel across the lane between the current and projected positions used by the previous detector. This caused a temporary loss of the warning in every original trial. On seed 72000 the car accelerated during that gap and collided. The updated detector also tests the closest approach to the local lane centre. It removed the warning gaps. The additional roadside cue persists as the walker starts moving toward the road.

![Requested and measured speeds for seed 72000](sudden-crossing.png)

In the matched trials the brake exceeded 0.5 within 0.13–0.20 s of the walker start command, on the first decision containing an active warning. The improvement comes from maintaining braking and approaching visible walkers more slowly. The experiments found no faster initial brake response. The minimum planar gap uses an approximate rectangular car and circular walker footprint. A zero estimate means the shapes touched or overlapped. Only the collision sensor counts a collision.

## Training and limitations

Starting from [the original actor](../actor-fit-20261217-105428-763096/model.zip), 30 supervised epochs used [4,000 new CARLA samples](../actor-collect-20261217-113000-205579/run.json) from seeds 81000–81015 and 7,288 earlier examples, with randomized traffic features. Training labels use observable traffic state. The supervised teacher does not run in evaluation. The update used behavior cloning without further PPO reward optimization. Emotion and fear terms remain enabled.

An active pedestrian conflict takes priority over nearby roadside distance. In the absence of an active conflict the new actor can receive the distance of a stationary or approaching walker beside its lane. This measurement is simulator-derived, with no occlusion model. The no-roadside test still includes the camera. These runs do not establish capability against someone emerging unseen from behind an obstacle. The test varies the walking side, speed and onset, but its layouts and number of seeds are limited.

## Full-route check

[Town03 results](../eval-A-mixed-20261217-113601-199451/results.json) cover route 63 → 154, seeds 93000–93005. The two dash episodes included three runners each. The remaining episodes included stationary walkers, a braking lead, 25 background cars and an empty street, separately. All six finished without a collision, red-light violation, recorded lead near miss or timeout. The actor stopped and resumed at every dash. The six estimated gaps ranged from 2.00 to 2.87 m. In the stationary control it requested 12 km/h throughout the 75 ticks when the light was green and a roadside person was within 15 m.

To watch three dashes, activate carla-ppo and run from the improved folder.

```bash
python eval.py --model runs/actor-fit-20261217-113051-812018/model.zip --town Town03 --route 63 154 --scenario dash --crossings 3 --seed 93000 --gui
```
