# Parked-van crossing test

The unchanged actor from actor-fit-20261217-113051-812018 ran in Town02 on route 28 to 83, with direct speed requests and PID steering. The 16 short windows used seeds 72000–72015. All 16 reached more than 5 m beyond the crossing without a collision. The 240-step time limit ends each window before route completion.

Eleven runners were fully hidden when they started moving, with a van visible and no pedestrian pixels for 36 to 64 consecutive frames. Six of those 11 appeared earlier in the drive before disappearing behind the van. Five other trials had some walker pixels visible at the trigger and are excluded from the hidden subset.

Median approach speed was 22.79 km/h for the hidden subset. Estimated planar clearance ranged from 0.90 to 2.51 m with median 2.25 m. The simulation gave the actor structured pedestrian data as soon as one projected pedestrian pixel became visible. It braked on the first decision with visibility after the dash in all 11 cases. A real detector might need more evidence. The active conflict flag split into multiple intervals for 1 of the 11 runners, so the HUD count can exceed the number of people.

The closest case was replayed in the GUI for the entire route using seed 72007. The runner was invisible for 55 ticks up to motion onset, reappeared two ticks after onset and the vehicle stopped and resumed. The conflict flag briefly dropped even while the walker remained visible, and the car briefly requested 12 km/h between STOP commands. The drive finished with no recorded collision, red-light violation or override. With only the van present the policy requested 25 km/h throughout the same 37–62 m approach and pass.

[Video excerpt](../eval-A-occluded-20261217-171426-512802/crossing.mp4) · [Full drive](../eval-A-occluded-20261217-171426-512802/results.json) · [Van-only control](../eval-A-parked-20261217-171618-861704/results.json) · [Trial data](visibility.csv)

Replay from the improved folder with carla-ppo active.

```bash
python -B -u eval.py --model runs/actor-fit-20261217-113051-812018/model.zip --town Town02 --route 28 83 --scenario occluded --crossings 1 --seed 72007 --num_episodes 1 --gui --video --port 2020
```
