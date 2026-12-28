# When does driving history help?

The strongest case was a temporary loss of a pedestrian track. The baseline
started accelerating again. With vigilance the same actor kept braking.
Repeated locations were useful when detections arrived late. The price
was substantial slowing even when nobody crossed.

[Watch the paired drive](runs/memory-pilot-20261217-231439-721571/tracking-comparison.mp4)
or [run the scenarios](README.md#earlier-supervised-pilot-for-short-term-vigilance-and-repeated-locations).

## What was compared

The [reference](runs/actor-fit-20261217-113051-812018/fit.json) started with
102,400 PPO steps using the A2 emotion and fear reward. Its speed actor
received two behaviour cloning updates. It uses simulator measurements,
camera features, a roadside distance cue and PID steering.

| Condition | Inputs beyond current observations |
| --- | --- |
| A | None. Original PPO+BC action checked at every step |
| B | Vigilance V, reset on every drive |
| C | Upcoming spatial risk M, reset for each independent sequence |
| D | Both |

The original actor never trained with nonzero V or M. The pilot froze
every active weight and fitted just the two unused input columns of the
first actor layer (128 parameters). We used 4,000 archived demonstration
examples from the roadside training set. During fitting we masked direct
pedestrian information and paired the original action labels with synthetic
high V for crossing conflicts or high M for nearby roadside observations.
This teaches an association with caution. These weights were frozen for
the trials. This experiment measures a specific supervised use of history,
without independent PPO training or a test of the emotion reward itself.

At 15 Hz, V retains an exponentially decaying sum of observed danger
with a one-second time constant, gain 0.8 and ceiling 1. M looks 25 m
ahead along the route. A visible conflict updates a 10 m segment keyed by
town, road, lane and longitudinal position at the end of a window. Its
peak danger fills 90% of the remaining capacity times that danger.
A confirmed clear passage retains 65% of the value. Passing a crossing
by 5 m sometimes ends the window before the entire segment is clear,
so some empty visits retain caution. The actor receives no planned
trigger, future visit label or hidden pedestrian position. The environment
scored with A3 and applied each requested speed directly.

## Results

CARLA 0.9.15, Town02, route 28 → 83, four scripted layouts, seeds
84500–84503. The two sets contain 120 encounter windows and 25,584
decisions. No speed assistance or emergency overrides occurred. Each
window ends on collision, departure, 310 ticks or passage 5 m beyond the
test site. A pass is local to the crossing. The runs do not establish full
route completion. Time is the median from reset to passage among passes.
Gap is the median estimated minimum planar body clearance after the
runner starts, including collision cases. Only the collision sensor counts
a collision. A zero estimate can occur without contact.

### Temporary loss of pedestrian tracking

After two conflict observations the simulator withholds the structured
walker track for up to 15 ticks. The RGB camera continues to see the scene.
The same four sites are used with intact tracking and a retreating walker.

| Condition | A passes | B passes | A / B gap (m) | A / B passage (s) |
| --- | ---: | ---: | ---: | ---: |
| Runner, missing track | 2/4 | 4/4 | 0.00 / 1.50 | 12.17 / 15.40 |
| Runner, intact track | 4/4 | 4/4 | 1.50 / 1.50 | 14.60 / 16.00 |
| Walker turns back, missing track | 4/4 | 4/4 | 1.83 / 1.83 | 12.50 / 14.93 |

Both failures were walker collisions. On seed 84500 both policies requested
STOP at ticks 143 and 144. At tick 145 the warning disappeared. A requested
25 km/h and hit the pedestrian on tick 155. B retained the warning and
requested STOP. B also waited longer in both control conditions. D would
receive the same inputs as B on these independent first visits.

### Repeated van crossings with immediate detections

Each site had three crossings and two empty visits, with the order varied.
The structured walker becomes available with the first visible pixel.
All policies without location history receive the same current measurements
for the same scene. Speeds can change visibility and the timing of the
distance-triggered dash.

| Condition | A | C | D |
| --- | ---: | ---: | ---: |
| First passes | 3/4 | 4/4 | 4/4 |
| Repeat passes | 8/8 | 8/8 | 8/8 |
| Median speed at repeat trigger (km/h) | 22.78 | 10.90 | 10.90 |
| Repeat gap (m) | 2.08 | 0.97 | 2.00 |
| Repeat passage (s) | 12.43 | 15.60 | 17.80 |
| Empty passes | 8/8 | 8/8 | 8/8 |
| Empty passage (s) | 10.40 | 15.60 | 15.60 |

A timed out once while waiting for an active conflict on the first visit.
C had empty memory then, so the different outcome cannot be credited to
memory. With immediate detection, C had smaller estimated gaps on seven
of eight repeat crossings. Lower speed alone did not guarantee clearance.
Six of eight A repeat runners and all eight C and D repeat runners had
zero pedestrian pixels at trigger, a visible van and a later reveal.

[Main visit data](runs/memory-pilot-20261217-231053-784148/visits.csv)
and [summary](runs/memory-pilot-20261217-231053-784148/summary.json).

### Follow-up with delayed detection

This exploratory stress test required six consecutive visible frames for a
structured walker detection. At 15 Hz this adds five frame intervals
(0.33 seconds) after the first visible frame if visibility is continuous.
RGB remains live. The same four sites had two crossings followed by one
empty visit. The shorter schedule and detection rule change together, so
compare conditions within this table.

| Condition | A | C | D |
| --- | ---: | ---: | ---: |
| First passes | 3/4 | 3/4 | 4/4 |
| Repeat passes | 3/4 | 4/4 | 4/4 |
| Median speed at repeat trigger (km/h) | 22.78 | 10.90 | 10.90 |
| Repeat gap (m) | 0.51 | 0.89 | 2.09 |
| Repeat passage (s) | 11.93 | 15.60 | 17.47 |
| Empty passes | 4/4 | 4/4 | 4/4 |
| Empty passage (s) | 10.40 | 15.60 | 15.60 |

Seed 84502 produced all three collisions. A and C both collided on first
exposure. C retained the previously observable conflict and passed on its
second visit, while A collided again. D passed both times. The estimated
repeat gap increased at all four sites for C and D versus A. Three A repeat
runners and all four C and D repeat runners were hidden at trigger. These
differences make this a comparison of complete behaviours, with no claim
that every model received the same number of hidden frames.

[Delayed detection visit data](runs/memory-pilot-20261217-231253-154787/visits.csv)
and [summary](runs/memory-pilot-20261217-231253-154787/summary.json).

## Research implications

Prioritize tracking interruptions for vigilance. Vary the duration and
include turns away and continuous tracking. For spatial memory, separate
the effects of detection delay, repeated visits and empty passages. A
fixed-time release test would help distinguish earlier braking from the
effect of a distance-triggered walker changing the timing of the encounter.
The current 50% increase in median empty-site time warrants testing faster
forgetting and less persistent braking. These four layouts are development
cases. Validate on new roads with matched training budgets and multiple
training seeds before claiming general superiority.

The [setup check](runs/memory-pilot-20261217-230946-426829/results.json)
used earlier retreat and trigger settings. It and the six-window video
replay are excluded from the 120 scored windows. In the original run
manifests the top-level variant identifies the base environment. Use the
per-window variant in visits.csv and the per-frame variant in steps.csv.

## Persistent event memory

Use `eval.py --memory-store PATH` with the PPO+BC reference and the
`occluded`, `parked` or `clear` scenarios. An occluded drive learns
from policy-visible pedestrian conflicts. The store keeps the existing
town, road, lane and 10 m segment key, the first observed traffic
context, peak risk, speed-request counts, peak applied brake and the
encounter outcome. A subsequent drive can read the file. Clear passages
beyond a remembered segment multiply its risk by 0.65.

The frozen pilot weights interpret the memory input M. M looks 25 m
ahead along the route and yields when a live pedestrian conflict is
reported. The policy continues to choose the speed with its current
observations. The store contains observed encounters and no scenario
or trigger information. A malformed store falls back to empty memory
and is preserved for inspection.

From this directory in `carla-ppo`, use a fresh run directory to repeat
the two-seed, cross-process comparison. The comparison reads the
recorded stores without updating them.

```bash
run=runs/persistent-memory-example
python -m memory_trials --persistent record --count 2 --port 2160 --memory-dir "$run/stores" --output-dir "$run/record"
python -m memory_trials --persistent replay --count 2 --port 2160 --memory-dir "$run/stores" --output-dir "$run/replay"
python -m memory_trials --persistent unrelated --count 2 --port 2160 --memory-dir "$run/stores" --output-dir "$run/unrelated"
```

The fixed-time runs release the walker at the same episode tick in each
pair. The braking measure is the distance remaining to the crossing
when a moving car first commands at least 0.05 brake within 40 m. The
gap measure is the smallest estimated body clearance after the walker
starts. The time measure ends 5 m past the crossing or at early
termination. See the [recording drives](runs/persistent-memory-20261223-122040/record/results.json),
[matched replays](runs/persistent-memory-20261223-122040/replay/results.json)
and [unrelated route](runs/persistent-memory-20261223-122040/unrelated/results.json).

All 28 final comparison windows passed without collision. The two-seed
fixed-time trials reduced mean speed at the trigger from 22.79 to
10.89 km/h and increased time to pass the crossing from 12.07 to
16.13 seconds. The van-only visits took 15.60 seconds with memory and
10.13 seconds with empty memory. The unrelated route produced identical
decisions in both arms. The 28 to 83 fixtures exposed some pedestrian
pixels at reset. On the separate [37 to 24 occlusion check](runs/persistent-memory-20261223-122040/occluded-replay/results.json),
the matching runner was first visible at tick 219 with memory, after
braking began at tick 132. The fixed-time release on that route was
tick 174 in both arms, and the memory car first saw the walker at tick 184.

The [initial replay](runs/persistent-memory-20261223-121800/replay/results.json)
kept M active during live conflicts. Its frozen policy sometimes chose
12 km/h when the live cue alone would have caused a stop, and the smallest
repeat gap fell to 0.89 m. The final input yields to a live conflict.
The initial unrelated-route control also reached its 310-tick limit
at a red light before the crossing in all four runs. The final unrelated
control used 37 to 24. These are short scripted tests with the archived
PPO+BC actor and its pilot weights.

## RGB van caution

The evaluation-only van caution arm uses the current 640 × 320 dashboard
RGB frame and the Van class from a frozen Open Images V7 detector. It
uses the model's documented confidence threshold of 0.25. A detection
supplies M = 0.6504603566814319, the stored segment risk from one
pedestrian encounter in seed 84610. A live pedestrian conflict sets M
to zero as it does for persistent memory. The RGB detector gets no
simulator actor labels or location data. [Detector weights and class configuration](https://github.com/CVHub520/X-AnyLabeling/blob/main/anylabeling/configs/auto_labeling/yolov8n_oiv7.yaml)

The [fixed case manifest](runs/van-caution-20261223-125051/cases.json)
records the detector fingerprint, prior encounter, sites, seeds and
arm order. Use `python -m van_caution_trials` in `carla-ppo` with
`--plan`, `--plan-sha256`, `--case` and `--port`. Run `--phase record`
first, then `--phase remembered` and `--phase unrecorded` in fresh
processes. The remembered phase compares an occluded runner and a
van-only visit. The unrecorded phase uses a separate route with a
van and no segment in the saved store. The two replay phases read the
store without updating it.

The study ran 27 comparisons across three new seeds. Each anticipatory
arm had zero collisions. Empty memory collided on the Town03 hazard.
The smallest hazard gaps were 2.17 m for persistent memory and 1.43 m
for van caution. At remembered van-only sites, the paired completed
drives added 5.70 s for persistent memory and 2.10 s for van caution.
At unrecorded van-only sites, persistent memory matched the empty
baseline's actions and van caution added 1.51 s on average. Seven
Town02 runs, including acquisition, reached the 60 s limit at a red
light before the passage endpoint. [Comparisons and failure records](runs/van-caution-20261223-125051/results.json)

### Thirty-seed follow-up

The [fixed follow-up protocol](runs/van-caution-30-20261223-131557/cases.json)
used seeds 85100–85129 and a 300 s limit for every drive. All 270
comparison attempts produced driving outcomes. At some Town02
locations CARLA placed the crossing beyond the prespecified 0.6 m
tolerance. The paired analysis retained 24 triplets in each condition
and used only the triplets in which all three methods passed for gap
and passage time. Collision rates used all eligible triplets with
terminal outcomes. The 95% intervals came from resampling whole sites
and retaining the pairs within them. The [results](runs/van-caution-30-20261223-131557/results.json)
and [failure ledger](runs/van-caution-30-20261223-131557/failed-runs.csv)
include the observed placements and outcomes for review.

## Trained vigilance with persistent memory

The evaluation-only wrapper feeds stored risk into the PPO+BC memory
slot. It keeps the saved vigilance response, live observations, recovery
supervisor, speed caps and rewards in the decision path. An empty store
matched the original controller for 4,500 ticks. All 76 vigilance tests
passed. [Empty-store check](runs/vigilance-memory-20261223-164455/parity.json)

In three fixed Town02 layouts, combined vigilance and memory passed
all three hidden crossings and two of three tracking-dropout runs.
Vigilance alone reached the 300 s limit in all six hazard runs.
Every dropout case included 15 masked ticks, and every timeout ended
with an unresolved crossing and a stopped ego vehicle. Both arms
recorded zero collisions. Memory added a mean 5.62 s on the three
van-only runs. The cases use distance-triggered pedestrians, so changes
in ego speed can change when the walker starts. [Plan](runs/vigilance-memory-20261223-164455/plan.json) · [Results](runs/vigilance-memory-20261223-164455/results.json) · [Failures](runs/vigilance-memory-20261223-164455/failures.json)
