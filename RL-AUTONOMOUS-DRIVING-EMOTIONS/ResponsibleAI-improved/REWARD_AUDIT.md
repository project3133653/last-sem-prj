# Reward audit for baseline A

## What changed

The A2 reward keeps the original emotion and fear weights. Every run records
the reward version in `run.json`. The formula used for each step is

```
base = motion_reward + terminal_reward - lane_cost - comfort_cost
       - approach_cost - risk_cost - signal_cost
reward = base + 0.10 * emotional_reward - 0.05 * fear_penalty
```

These terms and the wait flag are available in `steps.csv`. Speed and
distance are measured after each action. The crossing flag uses the light
state before crossing the stop line. The reward has no access to the planned
scenario label, trigger or future motion.

- A speed below 0.2 m/s within 10 m of a blocking signal or stopped lead,
  or within 12 m of a path-conflicting pedestrian, qualifies as waiting.
  A moving lead above the 0.5 m/s threshold cannot excuse an idle ego car.
  During waiting, the base offsets the maximum calmness bonus. Laziness
  and the red-light fear component are suppressed. Pedestrian danger,
  discomfort and rolling uncertainty can still reduce the total.
- The braking cost uses excess speed above a stopping profile with
  2 m/s² deceleration and 0.5 s of reaction time. It uses relative closing
  speed for the lead. The remaining margins are 2 m for stop lines, 3 m
  bumper gap and 5 m from the ego centre to a walker. A yellow light calls
  for stopping when the distance covers 0.3 s of travel and braking at
  4.5 m/s². These values are simulation tuning choices.
- Restlessness now increases with normalized absolute lane deviation.
  The danger penalty is quadratic, with less weight at low speed.
  Red crossings cost 100 each. Collisions and off-route terminations cost
  120. Completion earns 50. A simultaneous red violation is still charged.
  No action override is needed to compute these rewards.

## Reproduce

Run from ResponsibleAI-improved in the carla-ppo environment. The audit
starts a private CARLA server and uses a fresh output directory by default.

```bash
conda activate carla-ppo && test "$CONDA_DEFAULT_ENV" = carla-ppo || exit 1
python -m unittest discover -s tests
python audit_rewards.py --seed 100 --port 2020
```

The audit uses scripted target speeds without assistance. It checks the
observed encounters, trigger ticks, absence of overrides, per-step reward
identity and the ordering of both total and discounted returns. Results are
in `results.json` and full traces in `steps.csv`. Re-run after changing any
reward weight, route dynamics or control timing. Reward ordering on one
route does not establish driving performance.

## Verified comparisons

The run in `runs/reward-audit-02` used Town02 spawn indices 28 to 83,
seed 100, 15 Hz and gamma 0.99. Discounting starts at step zero. The
first three groups use short, fixed observation windows unless collision
ends them early. Timeout in those groups means the window ended.

| Situation | Better behaviour | Comparison | Discounted returns |
| --- | --- | --- | --- |
| Clear road, 100 steps | 25 km/h target | 12 km/h target, idle | 26.62 > 12.39 > −3.57 |
| Lead brakes, 110 steps | Early brake | Near miss, collision | 13.00 > −1.19 > −73.03 |
| Crossing, 255 steps | Yield and resume | Collision | 34.12 > −1.98 |
| Full route | Stop at signals | Run three red lights | 38.92 > 24.59 |

Both full-route probes reached the finish. Over 791 legitimate waiting
steps the new total was −0.11. Replaying the earlier reward code over
those same samples yielded approximately −56.88. The old total is an
estimate using the truncated whole metres for waypoint progress, 266
waypoints and zero initial progress and speed. See `before-after.json`.
The old reward also preferred obeying on this route, but the discounted
margin was only about 1.24. The new margin was 14.34.

## Unassisted pilot

After the ten scripted checks passed, a new PPO policy was trained for
10,240 steps with seed 100 on the audited route. The budget covers 20
rollouts of 512 steps. Training windows were capped at 640 steps to cycle
through encounters. That cap is too short to learn to complete a route
that requires long waits. The compliant scripted run took 1,465 steps.
No model, traffic assistance or emergency brake was loaded for training.

The following commands use new directories so the evidence stays intact.
Use the same route, start seed and three evaluation scenarios for each
checkpoint. The two original evaluation directories are
`runs/reward-reference-eval-01` and `runs/reward-pilot-eval-01`.

```bash
python train.py --steps 10240 --rollout 512 --max_steps 640 --schedule clear lead-clear lead crossing-clear crossing --route 28 83 --crossings 3 --seed 100 --port 2020 --output_dir runs/repeat-A2
python eval.py --model runs/repeat-A2/model.zip --schedule clear lead crossing --num_episodes 3 --route 28 83 --seed 200 --port 2020
python eval.py --model runs/ppo-check-09/model.zip --schedule clear lead crossing --num_episodes 3 --route 28 83 --seed 200 --port 2020
```

| Evaluation | Earlier 128-step checkpoint | New 10,240-step pilot |
| --- | --- | --- |
| Clear, seed 200 | Finished, 1 red violation | Finished, 3 red violations |
| Lead braking, seed 201 | Finished without collision, 1 red violation | Hit lead car at step 72 |
| Pedestrian, seed 202 | Finished without collision, 1 red violation | Hit first walker at step 162 |
| Peak speed | 11.74 km/h | 23.73 km/h |
| Requested speed | 12 km/h for all 3,900 ticks | 25 km/h for 866 ticks and 12 km/h for 27 ticks |

Neither policy requested STOP. The earlier car approached the hazards more
slowly, which changed the timing of the encounters. These checkpoints had
different training budgets and experience. The three episodes cannot
isolate the effect of reward changes or establish generalization. All
evaluation and training steps were checked for reward arithmetic and
absence of overrides.

**Recommendation.** Keep the pilot for diagnosis. Training included four
lead braking episodes and three crossing episodes with six pedestrian IDs
observed across them. Use shorter training routes with a hazard early in
each journey and repeated safe controls. Include complete light cycles
and restarts, then lengthen the routes and time limits. Compare independent
seeds under the same budgets and track completed routes, red violations,
encounters, collisions, genuine stops and restarts. Check STOP use and
responses to matched hazards before scaling up. Do not report assisted
runs as PPO performance.

