# Version 3 · Matched Town02 driving experiment

**B passed 32 of 36 short drills and A passed 28. Both struggled on full routes.** B cleared four more hazard cases, but on the original nine routes every B finish included at least one red-light violation. This training run does not establish an overall safety improvement.

[Interactive speed, braking and vigilance traces](drills.html) · [Per-case results](comparison.csv) · [Scores and timing](comparison.json) · [Schedule](schedule.json)

## Independent test road

The main comparison uses the final 204,800-step checkpoints and Town02 route 34 → 39. Each family has three hazard layouts, each paired with a clear control. A lead pass requires a minimum valid time to collision of at least 1.5 s. Pedestrian passes require reaching the endpoint after exposure, without a registered collision or signal violation. Estimated body clearance is reported separately. No cases timed out or lacked the required exposure on this road.

| Hazard only | A · Emotion and fear | B · With vigilance |
| --- | ---: | ---: |
| Sudden lead braking | 3/3 | 3/3 |
| Walking pedestrian | 1/3 | 3/3 |
| Visible runner | 1/3 | 2/3 |
| Temporary loss of pedestrian track | 1/3 | 2/3 |
| Camera blackout and track loss | 1/3 | 1/3 |
| Pedestrian retreat | 3/3 | 3/3 |
| **Hazards passed** | **10/18** | **14/18** |
| Clear controls passed | 18/18 | 18/18 |
| **All drills passed** | **28/36** | **32/36** |
| Simulator collision events ending a drill | 8 | 4 |

The four differences favored B on the medium and hard walks, the medium visible runner, and medium tracking loss. The medium blackout and hard runner, tracking loss and blackout caused collisions for both models. A lost track for 10 decisions before impact on the medium tracking-loss case. B completed the 12-decision gap and detected the actor again, but its estimated clearance reached zero.

**Clearance caveat.** The planar footprint estimate reached zero on four A passes and one B pass without a CARLA collision event. These were consecutive or individual zero estimates in the traces, not missing data. If those cases were excluded from successful outcomes, the pass counts would be 24/36 for A and 31/36 for B. B also had a 0.039 m estimated gap in the easy tracking-loss case. No pedestrian near-miss threshold was fitted to test results.

On the 28 cases both completed, A averaged 10.25 s and B averaged 10.62 s. On the 18 clear controls the means were 9.46 s and 9.59 s. Neither had a sustained unnecessary stop under the one-second rule on these clear controls.

## Full-route regression

The original nine cases reuse the prior full-route evaluator on 28 → 83 and 70 → 11. A clean finish requires reaching the destination without a collision or red violation. The earlier B checkpoint used a different training schedule and is shown for context.

| Policy | Finished | Clean | Collisions | Timeouts | Red violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Version 2 B | 5 | 5 | 4 | 0 | 0 |
| Version 3 A | 2 | 2 | 2 | 5 | 0 |
| Version 3 B | 8 | 0 | 1 | 0 | 15 |

| Full-route case | Version 2 B | Version 3 A | Version 3 B |
| --- | --- | --- | --- |
| clear | Success | Timeout | Success (2 red) |
| lead | Collision | Timeout | Success (2 red) |
| lead-clear | Success | Timeout | Success (2 red) |
| crossing | Collision | Timeout | Success (2 red) |
| crossing-clear | Success | Success | Success (2 red) |
| intact | Collision | Collision | Collision |
| blackout | Collision | Collision | Success (2 red) |
| truck | Success | Timeout | Success (2 red) |
| signals | Success | Success | Success (1 red) |

Version 3 B finished eight routes with 15 total red-light violations. Every finish included at least one. The separate signal results are a major regression. The blackout run included 15 masked decisions, and the physical truck replay confirmed disappearance and reappearance for B.

[Full-route traces](regression-20261220-112857-615893/results.json) · [Version 2 reference](../eval-B-20261220-091411-061634/results.json)

## Checkpoint selection

Each stage was reloaded and scored on the same 12 validation drills on 21 → 26 and a familiar signal route. Ranking weights each family equally, followed by fewer collisions, red violations, unnecessary clear stops and fewer steps among passes. Ties retain the earlier model. The separate test road never determined checkpoint selection.

| Stage | Cumulative steps | A passes / 13 | B passes / 13 |
| --- | ---: | ---: | ---: |
| Traffic signals | 20,480 | 8 | 8 |
| Emergency braking | 61,440 | 7 | 8 |
| Walking and running | 102,400 | 7 | 10 |
| Tracking loss, blackout, retreat and truck | 143,360 | 7 | 10 |
| Mixed | 204,800 | 9 | 10 |

The selected A model was the final checkpoint. B’s crossing checkpoint won the tie on time. It scored 31/36 on the test road. Its final checkpoint scored 32/36. The headline comparison uses the full equal budgets and preserves the selected checkpoints separately.

[Model A](A/model.zip) · [Model B](B/model.zip) · [A selection](A/selection.json) · [B selection](B/selection.json)

## What was held constant

- Both policies started from scratch with the same initial weights, PPO parameters, PID steering, frozen VAE, current traffic inputs and reward. The A3 adjustment was +0.10 × emotion − 0.05 × fear. No emergency overrides, extra vigilance rewards or location memory were used. Only B received vigilance.
- Both policies received the same ordered 400 blocks of 512 transitions. A collision can cause an earlier reset within a block. Equal time budgets do not guarantee equal numbers of encounters.
- The first partial baseline was discarded after an encoder cache changed the random sampling stream. The reported A used a fresh simulator and cache. It matched B’s first 2,658 actions before the first difference while vigilance was still zero. This is one training seed, with one drive per condition and some between-run variation. The results cannot isolate a general causal effect from vigilance.
- All 409,600 training rows, stage validation traces and paired evaluation traces were checked against the schedule, reward, control and history rules. The original B checkpoint was copied byte-for-byte. The corrected run and discarded preliminary baseline remain separate.
- The physical truck and traffic lights are familiar sites. The separate short truck test confirmed sight, cover and reappearance for both models. B reached the endpoint. A timed out before reaching the required 6 m beyond the crossing. That timeout is not a collision.

The next priority is retaining signal compliance while training emergency braking. Compare changes on separate validation sites and repeat across seeds before making safety claims.

[Implementation and live controls](../../V3.md)
