# Town02 evaluation of the 204,800-step PPO model

Version 2 completed five of nine routes without red-light violations. It resumed driving on green, but it collided in four of the five hazard cases. The truck crossing was the only hazard case it completed.

| Policy | Finishes | Clean finishes | Collisions | Timeouts | Red violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| B2 | 5 | 5 | 4 | 0 | 0 |
| B1 | 0 | 0 | 2 | 7 | 0 |
| A | 7 | 1 | 2 | 0 | 6 |

A clean finish requires route completion without a collision or red-light violation. Each cell below describes one deterministic trial. The first eight cases use Town02 route 28 → 83. The signal route uses 70 → 11.

| Case | Seed | B2 revised | B1 original | A baseline |
| --- | ---: | --- | --- | --- |
| Clear road | 71001 | Clean finish | Timeout | Finished, 1 red |
| Sudden lead braking | 71002 | Collision | Timeout | Finished, 1 red |
| Lead without sudden braking | 71002 | Clean finish | Timeout | Finished, 1 red |
| Walking pedestrian | 71003 | Collision | Timeout | Finished, 1 red |
| No crossing | 71003 | Clean finish | Timeout | Finished, 1 red |
| Runner in view | 84500 | Collision | Collision | Collision |
| Runner during blackout | 84500 | Collision | Collision | Collision |
| Pedestrian behind truck | 71004 | Clean finish | Timeout | Finished, 1 red |
| Signal route | 71005 | Clean finish | Timeout | Clean finish |

## What the revised policy did

- On the clear route, the policy requested 25 km/h as soon as the light turned green at each of three stops. Version 1 had timed out at the first junction.
- The [lead trace](B-28/lead.csv) shows maximum vigilance by step 47. The policy requested 12 km/h on steps 60 and 61, then returned to 25 km/h through the collision on step 72. It never requested STOP after lead braking began.
- For the [walking pedestrian](B-28/crossing.csv), the first active conflict was 14.36 m ahead along the route. All 28 conflict decisions requested 25 km/h. The [visible runner](B-28/intact.csv) and [blackout](B-28/blackout.csv) first registered at 4.37 m. The policy kept requesting 25 km/h in both. The blackout lasted eight decisions before collision. The intended mask length was 15.
- In the [truck replay](B-28/truck.csv), the visibility check confirmed first sight at tick 102, cover at 134 and reappearance at 150. Estimated minimum pedestrian clearance was 5.01 m. The active conflict first registered around reappearance. A did not meet the full visibility sequence, so its truck result only counts toward route outcomes. This pass cannot establish that vigilance retained a hidden pedestrian.

## Scope

B2 and A were tested in sequence. B1 comes from the [previous evaluation](../eval-B-20261220-003641-220693/results.json). All used fixed weights, 15 Hz, a 2,600-step limit, A3 emotion and fear rewards, no emergency brake or control overrides, and no video. PID handled steering. PPO chose the target speed.

The revised checkpoint received extra training, roadside distance, signal features, a new curriculum and changed PPO settings. A and B1 had 102,400 training steps each. A resumed training from a checkpoint. These development routes overlap training. The differences cannot be attributed to vigilance alone.

Next, investigate why maximum vigilance did not lead to sustained braking, starting with the walking pedestrian and the sudden lead stop. Compare against a revised A trained under the same settings before claiming an effect from vigilance.

[Step-derived comparison](comparison.csv) · [New results](results.json) · [Revised training plan](../train-B-20261220-004150-855913/plan.json)
