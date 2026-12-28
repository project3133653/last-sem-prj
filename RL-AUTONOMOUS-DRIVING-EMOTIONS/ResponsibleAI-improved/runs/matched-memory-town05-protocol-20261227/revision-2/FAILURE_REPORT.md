# Town05 new-town test — FAIL

All 96 scheduled drives are retained. The batch produced 74 passages, 14 collisions and eight timeouts. Valid remembered-hazard pairs averaged 3.42 s earlier braking and 0.25 m more minimum clearance with memory. The approved rule still failed because R7 at clock 183 introduced a timeout. The valid remembered empty crossings averaged 5.24 s of added passage time. No replay was used for this diagnosis.

[Approved protocol](approved-protocol.json) · [All 96 drives](execution/per-drive.csv) · [All 48 pairs](execution/paired.csv) · [Scoring summary](execution/summary.json)

## The 14 collisions

All contacts were with the scripted walker at tick 153. The walker was commanded to start at 139 and first moved at 140. It was about 1.22 m laterally from the lane centre and turning into the lane at the last pre-contact frame. Every collision had zero matched walker pixels and no structured pedestrian conflict at that frame. Recovery remained clear with its cap at GO. Every final driving decision requested GO and commanded zero brake. Initial warning-induced braking is described as observed, since the logs contain only the resulting action and incomplete policy inputs.

| Run IDs | Site and visit | Walker pixels and resulting control | Last pre-contact ego speed |
| --- | --- | --- | --- |
| 13, 14 | R2 exposure, both arms | Visible at ticks 124–130, all before movement. The one-frame gate passed while the actor was still at the curb, with no structured conflict. Brake was applied at 124–129. The walker disappeared from the pixel matches at 131, and the ego went into the moving crossing without a new conflict cue. | 23.5 km/h |
| 33, 34 | U3 unfamiliar hazard, both arms | Five consecutive visible frames at 136–140. The sixth never arrived. The structured channel did not confirm the walker, and there was no approach braking. | 22.8 km/h |
| 37, 38 | R4 exposure, both arms | Visible at 124–130 and filter-confirmed before movement. The ego braked at 124–129, then proceeded without a structured conflict after the pixels vanished. | 23.5 km/h |
| 47, 48 | U4 unfamiliar hazard, both arms | Visible at 133–138. Frame 138 met the six-frame gate while the walker was stationary. The ego braked for one tick. Pixels disappeared at 139, before movement or a structured conflict. | 23.0 km/h |
| 49, 50 | R5 exposure, both arms | Visible at 127–137 while stationary. The ego braked at 127–131. Pixels vanished before the pedestrian moved and the ego accelerated again. | 20.4 km/h |
| 68 | R6 remembered hazard, memory off | Visible at 133–138. The sixth frame and a single braking command occurred at 138 while the walker was stationary. No pixels from 139 through contact. | 23.0 km/h |
| 76 | R7 remembered hazard, memory off | Two isolated early frames at 10–11, then six at 132–137. The sixth frame and a single braking command occurred at 137 while the walker was still at the curb. Pixels were gone from 138. | 23.0 km/h |
| 95, 96 | U8 unfamiliar hazard, both arms | Visible at 133–138. A single braking command at 138 coincided with the sixth frame while the walker was stationary. Neither arm received a moving conflict cue. | 23.0 km/h |

The existing traffic logic distinguishes a sensor-confirmed walker from a conflicting walker. The standing actors were about 3.45 m off centre and stationary. Brief curbside visibility could affect caution while leaving the structured conflict absent. For U3 specifically, visibility extended one tick into motion but the six-frame gate had still not passed. Pose reconstruction puts the walker centre near or beyond the camera's lateral image edge as positive pixels disappear, then behind the dashboard camera at the last pre-contact frame. The archived data cannot isolate the contribution from the van, camera framing, terrain, or instance-mask association on the exact first zero-pixel frame. Identical collision outcomes in paired empty-memory arms show this mechanism can occur without a memory input. The R6 and R7 early-clock pairs have a pedestrian-motion mismatch first recorded at impact tick 153, which remains in the incident ledger.

## The eight timeouts

All eight ended at tick 4500 with unresolved recovery, zero target speed and full brake. In seven, the policy requested GO at the last tick with an action; in R7 run 78 it requested SLOW. Recovery capped each at STOP. The six-frame recovery rule requires a visible, non-conflicting walker at least 2.5 m lateral and not moving inward. The numbers below are calculated from saved positions and pixel counts. The complete internal track state and clearance counter were not saved.

| Run IDs | Site and visit | Detection and disappearance | Why recovery held through timeout |
| --- | --- | --- | --- |
| 1, 2 | R1 exposure, both arms | First structured conflict at 142. Last positive pixels at 169. | Four consecutive visible frames reached 2.5 m lateral, ticks 166–169. Tick 170 dropped from 13 pixels to zero, short of six. Stopped 4.73 m upstream. |
| 4 | R1 hazard, memory off | Conflict at 143. First loss at 145. Pixels returned at 151 and passed the six-frame filter at 156. Last positive pixels at 162. | The walker was only 1.51 m lateral at its last visible frame. Tick 163 returned to track loss before the clearance threshold. Stopped 2.76 m upstream. |
| 61, 62 | R6 exposure, both arms | Conflict at 142, brief loss at 144–146 and reacquisition at 147. Last positive pixels at 166. | Only tick 166 was visible at or beyond 2.5 m lateral. Pixels went to zero at 167. Stopped 3.84 m upstream. |
| 73, 74 | R7 exposure, both arms | Conflict at 142, loss at 144–146 and reacquisition at 147. Last positive pixels at 165. | Last visible lateral displacement was 2.33 m. It reached 2.61 m at tick 166, when pixels were already zero. Stopped 3.71 m upstream. |
| 78 | R7 late-clock hazard, memory on | Conflict at 186, loss at 189–190, pixels returned at 191, six-frame reacquisition at 196. Last positive pixels at 209. | At 209 the walker was 2.33 m lateral with 91 pixels. At 210 it was 2.61 m lateral and still moving outward, but zero pixels were matched. Recovery stayed in track loss through the limit. Stopped 3.77 m upstream. |

### Why R7 was a new timeout

The same pedestrian clock was used in runs [77](execution/77/result.json) and [78](execution/78/result.json). The no-memory car passed at tick 162, before the command at tick 183. The actor-only telemetry continued until after the crossing, and the pedestrian first moved at tick 184 in both runs. In run 78, stored risk of 0.7664 entered the policy at tick 91 with no walker pixels. The next driving request was SLOW and it commanded brake. The car was still 5.31 m upstream at the clock, detected the conflict at 186, and stopped. At the second disappearance its approximate dashboard-relative centre bearing moved from 47 degrees left at tick 209 to 50 degrees left at tick 210, consistent with the walker leaving the 90-degree view. The observations distinguish the approach effect of the stored risk from the final zero-speed command, which was imposed by the recovery cap. No pedestrian contact was recorded on either run.

The timeout pattern also occurred in both empty-memory exposure arms. Across all eight timeouts, lateral clearance and loss of matched pixels are sufficient to explain why visual clearance evidence never accumulated. Approximate bearings at final loss were about 50–57 degrees left of the camera axis, and a far-side exit from view is consistent with the saved poses. The exact cause of each dropout cannot be verified from centre bearings alone. The archived frames contain pixel counts and positions, without full camera poses, rendered images, pixel-association details or occluder IDs. No scripted dropout was configured for these drives.

## Why five sites recorded zero memory

History records an event only when the observation contains a structured pedestrian conflict. Visible pixels, passing the confirmation filter while the pedestrian is stationary, and an eventual collision do not by themselves create an encounter. None of these ten exposures logged a structured pedestrian conflict or any recorded segment. This is zero recorded risk for the intended location, not a retrieval-distance effect or evidence of a stored record at a different location.

| Site | Exposure IDs | Saved evidence |
| --- | --- | --- |
| R2 | 13, 14 | Visible during ticks 124–130 while stationary. No moving conflict was observed after release. Both collided at tick 153. |
| R3 | 25, 26 | Visible at ticks 105–109 while stationary. The car reached the passage boundary at tick 139, 5.33 m beyond the crossing. The first measured pedestrian motion was tick 140 during actor-only telemetry. |
| R4 | 37, 38 | Visible during ticks 124–130 while stationary. No moving conflict was observed after release. Both collided at tick 153. |
| R5 | 49, 50 | Visible during ticks 127–137 while stationary. Pixels were absent once the walker moved. Both collided at tick 153. |
| R8 | 85, 86 | Visible at 14–16 and 122–127 while stationary. At release, the pedestrian was already almost directly beside the dashboard camera by the pose estimate. No moving conflict was observed. Both passed at tick 156, with a minimum gap of 0.595 m. |

The collider type and final behaviour are recorded. The exact filter-level reason for the first missing pixels and the model's internal reasons for a particular GO or SLOW choice are not established by this archive. All conclusions above are drawn from the saved outputs and the unchanged implementation.
