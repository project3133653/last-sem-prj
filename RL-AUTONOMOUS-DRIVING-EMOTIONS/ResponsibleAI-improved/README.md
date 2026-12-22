# ResponsibleAI improved

This folder contains the revised emotion and fear baseline A. It uses its own
copy of the pretrained VAE and starts PPO with fresh weights. Run the old
two-action checkpoint in the original folder. The new policy has three
actions and a different observation space.

[Reward audit and unassisted pilot](REWARD_AUDIT.md) includes the A2 scoring rules, matched CARLA checks and checkpoint comparison.

## Evaluate the PPO+BC reference

To watch the latest PPO+BC checkpoint with its original full brake on STOP,
run this from the improved folder with `carla-ppo` active. The evaluator
starts CARLA and records the braking mode in `run.json`.

```bash
python eval.py --original_braking --scenario clear --seed 205 --gui
```

Omitting `--original_braking` enables red-light brake modulation. To watch a
crossing episode with that controller, run

```bash
python eval.py --scenario crossing --seed 202 --gui
```

The default checkpoint is `runs/actor-fit-20261217-113051-812018/model.zip`.
It started with 102,400 PPO steps using emotion and fear (A2), followed by
two behaviour cloning passes. Its roadside-distance input is enabled. Inference
uses the learned speed policy, PID steering and simulator-derived traffic
features. The current environment scores the drive with A3. Compare safety
and completion across reward versions.

For the independent PPO-only comparison, use
`--model runs/curriculum-A-20261217-194107-563868/model.zip`. The earlier
A2 checkpoint remains available at `runs/curriculum-A-20261217-101058-467140/model.zip`.
The training launcher still starts fresh PPO and refuses supervised checkpoints
on resume. No existing weights are overwritten.

## Paired pedestrian crossings in three towns

From this folder in `carla-ppo`, run a single location or the full sequence.
Each drive uses the original PPO+BC checkpoint, original braking, seed 72007,
25 traffic vehicles and CARLA's traffic lights. The default is `town02-28`.

```bash
python eval_blind_pair.py --site town03-67 --gui
python eval_blind_pair.py --site all --gui --video
python eval_blind_pair.py --site all --wait
```

| Town | Site names and spawn routes |
| --- | --- |
| Town01 | `town01-105` 105 → 164, `town01-116` 116 → 94, `town01-239` 239 → 245 |
| Town02 | `town02-28` 28 → 83, `town02-37` 37 → 24, `town02-11` 11 → 34 |
| Town03 | `town03-67` 67 → 15, `town03-92` 92 → 208, `town03-93` 93 → 235 |

The first pedestrian crosses 12 m before the runner's site. A parked van
obstructs the approach. When the car centre is within 4.6 m of the last
crossing, the runner starts moving at 5.2 m/s. With `--wait`, that pedestrian
stays at the curb. The original Town02 drive also has two earlier crossings.
These sites were selected to reproduce failures and are development fixtures.

Each invocation creates a fresh `runs/paired-crossings-*/` directory. Each site
has its own `run.json`, `steps.csv`, `results.json` and optional `replay.avi`.
Use `runner_collision` to identify contact with the final pedestrian. Check
`clean_finish` on the matched waiting run. A new CARLA window opens for each
site when running the sequence with `--gui`.

## Train defensive vigilance through reward

[Reward experiment, controls and results](VIGILANCE_RL.md)

Use `python -u train_vigilance.py` to train two small policy branches with
the same frozen PPO+BC driver and the same emotional history input. Only
one run includes the additional risk penalty and temporary relief from
the inactivity penalty. No teacher examples enter this PPO optimization.
Use `python -u eval_vigilance.py PAIR_DIRECTORY --count 1 --cases blackout --gui`
to compare the baseline, observation-only control and reward-trained policy.
The chase view remains visible during the simulated onboard camera blackout.

## Earlier supervised pilot for short-term vigilance and repeated locations

[Read the 120-window pilot and watch the comparison](MEMORY_PILOT.md).

Run each command separately. Each starts an isolated CARLA server.

```bash
python -u memory_trials.py
python -u memory_trials.py --group repeat --short --confirm-ticks 6 --port 2030
python summarize_memory.py RUN_DIR
```

Replace RUN_DIR with the printed folder. For a short GUI repeat use
`python memory_trials.py --group tracking --count 1 --gui`. To watch a
location sequence, use `--group repeat --count 1 --short --gui`. Add
`--video` to capture the drive. Use `--variants A B C D` for all four
conditions. With no explicit selection the single visits compare A with B
and repeated visits compare A with C and D. Location memory starts empty
on each independent sequence, so D and B receive identical inputs on first
visits. The per-episode variant is recorded in results.json and steps.csv.

* A has zero history inputs. B uses vigilance. C uses spatial memory. D uses both.
* A runner crosses, retreats, or crosses under intact tracking. In the first
  two conditions the structured pedestrian track drops for up to 15 ticks
  after two conflict observations. RGB stays available. The retreat starts
  after four walking ticks.
* Repeated visits alternate runners and empty vans. The short sequence uses
  two runners and one empty van. A visible camera pixel starts the detection
  streak. The six-frame test requires consecutive frames. It delays the
  structured channel only. Check the recorded pixels before classifying a
  runner as hidden. Camera visibility and detection confirmation are distinct.
* The scoring window ends at collision, departure, 310 ticks or 5 m past the
  site. Minimum body gap approximates planar clearance from motion command
  to passage. A zero estimate is not necessarily a collision. CARLA's sensor
  defines collisions. Timed-out windows are incomplete.
* A frozen PPO+BC actor receives two additional fitted columns. These use
  archived demonstrations with synthetic history replacing some direct
  pedestrian cues. No test labels or trigger metadata enter the policy. All
  previously active weights remain frozen. The script checks the original
  policy's prediction on each zero-history frame. This is a feasibility pilot,
  not a comparison of independently trained agents.

## Evaluate traffic and pedestrians together

Use `--with_traffic` to add Traffic Manager vehicles to the same episode
as the selected hazards. From the improved folder in `carla-ppo`, run the
following to watch 25 vehicles and three runners emerging from parked vans.

```bash
python -B -u eval.py --town Town02 --route 28 83 --scenario occluded --with_traffic --crossings 3 --vehicles 25 --seed 72007 --num_episodes 1 --gui --video --port 2020
```

To evaluate parked-van crossings, ordinary crossings and sudden dashes
on successive seeds with background traffic in every episode, run

```bash
python -B -u eval.py --town Town02 --route 28 83 --schedule occluded crossing dash --with_traffic --crossings 3 --vehicles 25 --seed 72007 --num_episodes 3 --port 2020
```

The pedestrian sites and parked vans spawn before background cars.
When crossing sites are present, the spawner gives priority to streets
within 30 m of the route. It uses a separate random stream for vehicle
placement. The `--vehicles` count excludes parked vans, walkers and
scripted leads. Check `traffic_vehicles` for the actual count, which can
be lower when spawn points are occupied. The existing `traffic_actors`
count includes all scenario actors.

`results.json` includes `crossing_traffic` for each walker in a combined
episode. Measurements use the scripted walking interval and actual walker
speed over 0.2 m/s. The nearby count uses a radius of 25 m from the ego
vehicle. Moving traffic means Traffic Manager vehicles traveling above
1 m/s. Distances use actor positions and include surrounding streets.
They do not measure bumper gap or imply a collision course. The
per-tick `nearest_traffic_m` and `nearest_moving_traffic_m` fields in
`steps.csv` are for analysis only. The checkpoint receives no new inputs.

## Pedestrians emerging from behind parked vans

From this folder with `carla-ppo` active, test a parked-van crossing in Town02.

```bash
python -B -u eval.py --town Town02 --route 28 83 --scenario occluded --crossings 1 --seed 72007 --num_episodes 1 --gui --video --port 2020
```

The chase view includes the actual policy camera at bottom right. The
`occluded` scenario places a braked Sprinter beside the lane before each
runner. A second camera has the same dashboard mount, resolution and field
of view as the RGB input. Only a walker with at least one rendered
pedestrian pixel in its projected bounding box can enter the structured
observations. Segmentation supplies this
visibility check during simulation. The policy still receives CARLA-derived
distance and velocity measurements once visible. No model weights change.
Other scenarios retain their existing observation logic.

For a parked vehicle without a runner, use `--scenario parked`. The
`--crossings` count specifies the number of parking sites as well. Use
the same seed and check spawn success for matched comparisons. Route
geometry, the viewing angle and curb positions can leave a walker partly
visible. Only call a trial hidden at onset when a van was visible, the
walker had zero pixels at the trigger, and the walker subsequently
appeared. This does not mean the walker was never visible farther away.

In `results.json`, `hidden_ticks` is the length of the uninterrupted
hidden interval immediately before and including the trigger decision.
`reveal_tick` is the first decision with visible pixels at or after the
trigger. `first_visible_tick` also accounts for any earlier sighting.
`brake_from_reveal_s` uses the first brake command above 0.5 at or after
the trigger. A response on the first visible decision is zero ticks at
15 Hz. This metric does not estimate real-world reaction time.

## Sudden pedestrian crossings

Use the default PPO+BC baseline from this folder in `carla-ppo`.

```bash
python eval.py --town Town03 --route 63 154 --scenario dash --crossings 3 --seed 93000 --gui
```

Use a new seed for another layout. The `dash` scenario chooses left or right,
varies the site within the available straight segments, and commands a
3.8–5.5 m/s run when the ego centre is 5.6–9.2 m from the site. The person
starts beside the road and runs across under walker physics. No teleporting
or airborne jump is involved. For a stationary comparison, repeat the same
seed and route with `--scenario dash-clear`. The camera stays live.

The actor receives an active-conflict flag and distance. Between now and
1.5 s ahead, the detector also checks closest approach to the local path.
The baseline receives the distance of an active crossing conflict. The
roadside-distance cue is available in the absence of an active conflict. No policy receives the scripted crossing location, trigger time,
chosen speed or random seed.

Each `dashes` entry in results.json reports the first command tick, first
measured motion, first policy warning, brake above 0.5, stop, and passage
5 m past the site. Distances for triggers and warnings are from the ego
centre. Minimum gap approximates planar clearance between the vehicle box
and walker footprint, clamped at zero. CARLA's collision sensor defines
collisions. A short test reaching its time limit can clear the hazard
without completing the route. Evaluate passage and route completion separately.

## Evaluate PPO on another map

To run the default PPO+BC policy in Town03, use the following four-episode drive.
The schedule runs three crossings, a braking lead, 25 traffic vehicles and
the clear control in separate episodes. The GUI and run.json identify the map.

```bash
python -B -u eval.py --town Town03 --route 63 154 --schedule crossing lead traffic clear --num_episodes 4 --crossings 3 --vehicles 25 --seed 202 --port 2020 --gui
```

Evaluation accepts `--town Town01`, `--town Town02` (default) or
`--town Town03`. Spawn indices are specific to each map. The launcher changes
only a temporary copy of the CARLA configuration and verifies the loaded town.

A3 synchronizes the ego control RPC before each tick and logs requested and
applied throttle and brake. A3 subtracts commanded throttle when the decision
observation contains a pedestrian within 15 m. The 0.10 emotion and 0.05 fear
weights remain in place.
New PPO training uses seeded crossing variation by default. A2 training plans
cannot be resumed as A3. Evaluation retains fixed sites, 16 m triggers and
1.5 m/s walking speed unless `--vary_crossings` is supplied. With variation,
site targets shift by up to 12 m subject to route constraints, triggers range
from 15 to 20 m and walking speeds range from 1.25 to 1.8 m/s.

`pedestrian_stops` retains its original under-10-m criterion. The separate
`pedestrian_decisions` field describes each continuous encounter using the
pre-action actor ID. It records command changes, the first stop distance from
the ego centre, ticks below 0.2 m/s, and the first tick above 1 m/s after the
encounter clears. A stop during a conflict can also coincide with a red light.
`clean_finish` means a route completion without recorded red violations.

## Compare PPO training speed

When the workstation is idle, activate `carla-ppo` and run the following
from this folder. Each command starts fresh headless Town02 signals runs
on CPU and CUDA in sequence. Use the second command to check for order effects.

```bash
python -u benchmark_ppo.py --carla
python -u benchmark_ppo.py --carla --gpu-first
```

Each device gets a 512-step warm-up followed by 2,048 timed steps with
PPO optimization and rollout collection. The comparison includes CARLA
ticks, resets within the measured interval, CPU camera encoding and CSV
logging. It excludes server startup, model initialization and checkpoint
writing. Only PPO changes device. Matched seeds do not guarantee identical
driving across devices. A CUDA/CPU ratio above one favors CUDA. If the two
runs disagree, increase the sample with `--rollouts 10`.

The default port is 2010. Results go to a fresh `runs/benchmark-*/summary.json`.
The script never loads or saves policy checkpoints. Omit `--carla` for a
synthetic policy-only check with no simulator or camera inference.
The regular training launcher continues to use CPU.

## Start the unassisted curriculum

Open a terminal on the CARLA workstation. From any directory, run

```bash
~/Carla-project/RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-improved/start_training.sh
```

The launcher activates and verifies carla-ppo, changes into this project and
starts a private CARLA server for each stage. No manual server is needed.
Append `--gui` to watch the chase camera during training. The GUI caps
simulation at 15 Hz, so a full run takes at least 1 hour 54 minutes with
rendering. Default headless mode prints live statistics every 128 steps.
Use `--plan` to preview the settings or `--check` for scripted CARLA
preflight checks. Neither option performs training. The launcher accepts
`--port` and `--seed`, defaulting to 2010 and 100.

| Stage | Town02 route | Steps | Episode limit | Schedule |
| --- | --- | ---: | ---: | --- |
| Signals | 70 → 11 | 20,480 | 1,100 | Short signal approach without extra actors |
| Braking | 28 → 83 | 20,480 | 400 | Lead braking, constant lead and empty road |
| Pedestrians | 28 → 83 | 20,480 | 480 | One early crossing, clear controls and lead braking |
| Mixed | 28 → 83 | 40,960 | 2,600 | Longer journeys with three crossings or 25 traffic vehicles, lead events and controls |

These are development budgets. Stages advance on step count, without a
performance gate. The same PPO weights and optimizer carry across stages.
New runs initialize from scratch. The action override and assistance options
are disabled for the whole curriculum. Seeds advance by 10,000 per stage.
Short episode limits deliberately repeat encounters. A timeout isn't a
completed route. STOP percentages describe sampled requests, not safe stops.

The printed `runs/curriculum-A-...` directory holds the plan, a folder per
stage with `run.json`, `steps.csv`, `server.log` and a stage checkpoint,
plus the final `model.zip` at the top level. The launcher refreshes
`latest.zip` after each completed 512-step PPO update. Ctrl+C stops a run.
Once a checkpoint exists the launcher prints a resume command on interruption.
Pass the run directory to `--resume`. Resuming creates a fresh directory
and reloads the last saved weights, optimizer and step count. The current
stage restarts its episode schedule and random streams, so this is not
a frame-for-frame continuation.

To evaluate the finished model, activate carla-ppo in the terminal and
run the following from this folder with the printed path in place of RUN_DIR.

```bash
python eval.py --model RUN_DIR/model.zip --schedule clear lead crossing traffic --num_episodes 4 --seed 200 --gui --video
```

Check collisions, red violations, actual stops and restarts separately.
The example tests new seeds on a familiar route. Reserve other routes
for the held-out comparison.

## Run locally

Start in the workspace root. Use the existing carla-ppo environment in each shell.

```bash
conda activate carla-ppo && test "$CONDA_DEFAULT_ENV" = carla-ppo || exit 1
cd RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-improved
python -m unittest discover -s tests
python eval.py --probe speeds --route 28 83 --max_steps 165 --gui --video
```

The probe commands 25, 12, 0 and 25 km/h at three-second intervals. It tests
actuation independently of any learned behaviour. The launcher starts its own
offscreen CARLA 0.9.15 server. The GUI is a separate chase camera. Escape or
closing the window interrupts the run. Set CARLA_ROOT if the simulator moves.
Use --port to change the default port 2010. Keep its next two ports and
the Traffic Manager port (base + 6000) free.

## Optional controller diagnostics

Evaluation defaults to Town02 route 28 to 83, three pedestrians in each
crossing episode and a 2,600-step limit to allow time for red lights.
Use `--route 0 72 --crossings 1 --max_steps 1500` for the old setup.
Training keeps the old defaults. Use matching explicit options for comparisons.

**Assisted runs measure the combined controller.** The optional `--assist`
flag applies rules after policy inference. In low danger with no crossing
pedestrian, the 12 km/h request becomes a 25 km/h cruise target. The rules
limit the target for red and yellow signals, projected pedestrian crossings
and vehicles ahead. The car resumes when the constraint clears and the policy
requests movement. A policy STOP remains a stop. Assistance uses simulator
measurements and can override most requests from a lightly trained policy.

Omit `--assist` and `--emergency_brake` for the policy alone. Training and
scripted probes do not use the cruise or signal assistance. Keep the results
of assisted runs separate from learned policy scores. No extra training is
required to use either evaluation mode.

The GUI and video show the request, target, controlling rule, upcoming light
and pedestrian count. The trace records these decisions in `requested_kmh`,
`target_kmh`, `control_reason`, `override` and the decision-time distances.
Episode summaries include override steps, actual peak speed and crossing
locations and triggers. A stop requires speed under 0.2 m/s within 6 m of a
red stop line or 10 m of an active pedestrian. Each ID counts once per episode.

## Verify the scenarios

```bash
python eval.py --probe go --schedule lead lead-clear crossing crossing-clear --num_episodes 4 --route 0 72 --crossings 1 --max_steps 110 --gui --video
python eval.py --probe go --scenario traffic --vehicles 25 --gui --video
```

The GO probe intentionally holds a moving target. Expect collisions in the
scripted hazard cases. This is a simulator test. The commands above do not
evaluate a trained model. The optional --emergency_brake flag overrides
a moving request at valid same-path lead TTC below 1.5 s. Leave it off for
policy comparisons unless it is part of every run.

| Scenario | Setup |
| --- | --- |
| clear | No extra actors. Traffic lights remain active. |
| lead | A car starts about 14 m ahead, brakes after travelling 12 m and releases after four seconds. |
| lead-clear | Same car and initial speed without the brake command. |
| crossing | Each walker starts independently when the car gets within 16 m along the route. |
| crossing-clear | Same road without the walker. |
| traffic | Traffic Manager vehicles with seeded spawn selection, default 25. |

Set `--crossings N` for the crossing episode. Sites are on straight sections
away from junctions and stop lines, separated by at least 28 m. If a site
is occupied the script tries another waypoint. Short routes may need fewer
crossings. The original single walker on route 0 to 72 stays at waypoint 24.
By default a schedule cycles through individual scenarios on reset.
Add `--with_traffic` to include background vehicles in every episode. Episode seeds
increment from --seed (default 100). Use separate single-scenario commands
with the same seed for matched comparisons. Use the same split of routes,
scenario order, override setting and budget across experiments.

## PPO training and evaluation

For a short software check, run the following commands once with new output paths.

```bash
python train.py --steps 64 --rollout 32 --max_steps 40 --scenario lead --output_dir runs/example-smoke
python eval.py --model runs/example-smoke/model.zip --scenario traffic --vehicles 25 --max_steps 100 --gui --video
```

For a longer development run, choose a budget divisible by the rollout length.
This example includes both hazard and clear episodes.

```bash
python train.py --steps 20480 --rollout 2048 --seed 100 --schedule clear lead-clear lead crossing-clear crossing traffic --output_dir runs/example-A
python eval.py --model runs/example-A/model.zip --schedule clear lead-clear lead crossing-clear crossing traffic --num_episodes 6 --seed 200 --gui --video
```

Each invocation uses a new directory in runs unless --output_dir selects
another unused path. A temporary directory inside each run holds a copy
of the Linux CARLA executable and a private map configuration. Large
assets are symlinked. The launcher uses Epic quality because this host's
Low renderer repeatedly crashed near the first turn. No changes to the
installed engine configuration are required. run.json contains the setup. steps.csv records the
action selected from the prior observation, the applied controls, and the
resulting measurements and rewards. decision_ttc_s precedes the action and
ttc_s follows it. Blank TTC means there is no valid closing conflict.
Evaluation also writes results.json and, with --video, replay.avi.
The timeout outcome means the episode reached the step cap. The scripts
save a PPO model only after training. A smoke checkpoint has no established
driving ability.

## Design and limitations

- Gymnasium with Stable-Baselines3 2.3.2 in carla-ppo. The simulator ticks at
  15 Hz. A bounded speed controller applies throttle or brake. PID controls
  steering. On an unobstructed red approach within 8 m, a policy STOP
  cuts throttle and adjusts brake pressure using speed and the remaining
  bumper distance, aiming for 2 m before the line. The controller holds
  the brake at rest. Nearby leads, pedestrian conflicts and emergency
  stops retain full braking. The policy still chooses when to request
  STOP and when to move. Compare runs using the same controller version.
- The policy receives the camera VAE mean, vehicle controls and speed,
  local waypoints, traffic signals, lead gap and closing speed, TTC and its
  validity, pedestrian path proximity and current danger. Both reserved
  vigilance and memory slots stay zero for A. The memory pilot varies these inputs.
- The structured traffic measurements use CARLA actor state projected onto
  the planned route. These are simulator observations with no occlusion model.
  The occluded scenario adds a dashboard visibility test.
  There is no learned pedestrian detector or lane-change action.
- The base reward measures progress, lane deviation, speed changes, danger,
  red-light crossings, collision and completion. Each step adds 0.10 times
  the original emotional reward and subtracts 0.05 times the fear penalty.
  The shaper resets on every episode. The coefficients are starting values.
- A lead encounter tracks the nearest same-path actor until it changes or
  the episode ends. A valid TTC below 1.5 seconds can produce one near miss.
  A collision in that encounter takes priority. Pedestrian counts track
  continuous path conflicts. Red violations use front-bumper stop-line
  crossings. A step cap can end a trial before an encounter resolves.
- This setup is for controlled experiments in CARLA. The probes validate
  the interface and scenario timing. They don't establish policy performance.
