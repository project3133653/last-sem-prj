# Why the 204,800-step policy kept driving

**The policy reads vigilance. It rarely translates that signal into braking in the four failure cases.** Removing vigilance changed two of 68 decisions in the selected danger windows. Both were brief slowdowns behind the lead car. Setting vigilance to 1 on every observation in those windows produced no STOP decisions either.

## What changed when vigilance was removed

Each row uses the same observations from the normal replay. Only the vigilance slot changes in the second probability column. GO requests 25 km/h, SLOW requests 12 km/h and STOP requests zero. The deterministic policy selects the highest probability at each step. Probabilities are averages over the indicated decisions, not estimates of collision rates.

| Decision window | Decisions | GO with learned policy | GO with V set to 0 | STOP with learned policy | Chosen actions with vigilance |
| --- | ---: | ---: | ---: | ---: | --- |
| Lead vehicle, time to collision ≤ 2 s | 22 | 82.0% | 88.8% | 0.52% | 20 GO, 2 SLOW |
| Walking pedestrian, active conflict | 28 | 96.9% | 98.1% | 0.49% | 28 GO |
| Visible runner, active conflict | 10 | 77.6% | 88.6% | 2.53% | 10 GO |
| Runner, masked decisions only | 8 | 93.4% | 95.9% | 1.83% | 8 GO |
| Truck, active pedestrian conflict | 20 | 48.7% | 55.7% | 33.3% | 11 GO, 2 SLOW, 7 STOP |

In the separate live replays the same four collisions occurred in both conditions. Collision steps were 72, 101, 136 and 136, respectively. Both policies completed the truck, clear-road and steady-lead cases with zero red violations. The truck replay confirmed initial sight, occlusion and reappearance in both conditions. Both had approximately 5.03 m minimum walker clearance.

The truck pass is sensitive to the signal input. On the same 20 observations, replacing the structured traffic-light information with the absent-light values changed all nine slowing or stopping decisions to GO. Removing only vigilance left seven STOP decisions. The image encoding, motion and road geometry stayed fixed. This tests sensitivity to a feature and does not show what would happen on a physically different road.

## Learning and rewards

- **Braking was weak early and weakened further.** The 112,640-step runner checkpoint chose SLOW on 7 of 10 visible-runner observations and 8 of 8 blackout observations. The final checkpoint chose GO throughout. None of the six checkpoints chose STOP on any of the 68 failure-window observations. In separate live drives the braking, pedestrian and runner checkpoints all collided in their respective tests. Reverting to those checkpoints would not resolve these four cases.
- **Visible hazards were already costly.** From the start of the windows above until the decision before impact, undiscounted rewards totaled −48.98 for lead braking, −58.09 for walking and −32.60 for running in view. Each collision carried an additional −120 terminal term. Simply increasing the collision penalty is a poor first experiment.
- **The blackout removed immediate hazard costs.** During the seven masked steps before impact, the car earned +3.73 in total. Vigilance decayed from 0.94 to 0.59 over the eight masked decisions. The critic estimated +28.66 at the first masked decision. The realized discounted return on that trajectory was −108.16 at γ = 0.99. The critic estimates expected return under a policy, so a single deterministic replay is not a calibration study.
- **The training schedule favored signal practice.** In the final 61,440 steps, 20,577 decisions were within 10 m of a red light, 1,579 involved an active pedestrian conflict and 587 had lead time to collision ≤ 2 s. These counts can overlap. All 17 completed lead-braking episodes in that stage ended in collisions. There was no dedicated blackout training in this profile. The exposure imbalance is a plausible contributor, not proof of causation.

## Recommended next experiment

Keep the controller and shared emotion and fear reward fixed. Give A and B matched short drills for sudden lead stops, crossings and temporary tracking loss, alternating each with the corresponding clear case. Keep the evaluation seeds out of training. Track collisions, unnecessary stops, red violations and clean finishes on separate validation scenes at every stage. First check whether the agents learn sustained braking in visible hazards. Then compare the models during tracking loss. A reward change, if tested later, should be a separate experiment.

## Evidence and limits

Town02 route 28 → 83, CARLA at 15 Hz. The 14 paired trials used frozen revised B weights, seed 100 in training, zero location memory, no emergency override and no recording. Each condition ran once per case. In the zero condition only the policy's vigilance slot was zeroed. The simulator still computed and logged its unmodified history. This is a within-model test, not an independently trained comparison with Model A. Four additional live runs used the earlier checkpoints.

[Paired outcomes](results.json) · [Earlier live runs](earlier/results.json) · [Input sensitivity](sensitivity.csv) · [Stage comparisons](stage_comparison.csv) · [Blackout rewards](replay/blackout-actual.csv) · [Blackout probabilities](blackout-probabilities.csv) · [Training plan](../train-B-20261220-004150-855913/plan.json)

