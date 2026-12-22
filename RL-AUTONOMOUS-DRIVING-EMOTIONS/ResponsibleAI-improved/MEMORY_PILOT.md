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
