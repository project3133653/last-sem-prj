# TransFuser++ in Town02

This is a standalone viewing test with one frozen model. It runs outside the A–D training and evaluation code. It does not add our emotion, fear or vigilance logic.

From the Carla-project workspace run `./run_transfuser.sh`. The equivalent launcher in this folder is `./run.sh`. Both use the existing carla-ppo environment. The second launcher also works from a fresh project checkout placed beside CARLA_0.9.15 in the same directory layout.

The first launch on a new machine fetches the model and code, then installs extra packages under `local/packages`. The existing setup uses Python 3.10, CARLA 0.9.15, Torch 2.5.1 with CUDA, torchvision 0.20.1, NumPy 1.26, OpenCV, SciPy and Pygame. No separate CARLA server is required. Wait for the simulator and GPU to start before the window appears.

- Press **Tab** to switch between the chase camera and the unprocessed front camera view with a display overlay. The overhead graphics are never passed to the model.
- Press **Esc** or **Q** or close the window to exit. The launcher manages its own simulator on ports 2090–2092. Use `--port 2110` to pick a different block.
- `./run.sh --record` also saves an MP4. Each run gets a new folder in `local/runs` with a CSV trace, summary and server log.
- `./run.sh --headless --record --seconds 120` runs without a viewer. The limit is in simulated seconds. Video playback is 20 fps. Live speed depends on GPU throughput.
- `./run.sh --route 28 83` extends the route to a further junction where the agent can wait for a long time. The demo ends within 4 m of the destination, on a collision, or at the time limit.

The default route runs from spawn point 28 to 57 with traffic signals, clear weather and no background actors. Expect a short initial brake and possible red-light waits. This demo uses a local route outside the leaderboard harness. Town02 was part of the all-towns training set. The vehicle is driven by the published sensor agent with front RGB, LiDAR, GNSS, compass, speed and navigation inputs. Only the viewer uses the chase camera. A collision sensor records contact.

## Source and local adaptations

[CARLA Garage](https://github.com/autonomousvision/carla_garage/tree/48e6a6dbcb133220333bd65e242fbc2b492bb15b) by Bernhard Jaeger, Julian Zimmerlin, Jens Beißwenger, Kashyap Chitta and Andreas Geiger supplies the MIT-licensed inference source. Its license is saved in `local/LICENSE`. The [published weights](https://s3.eu-central-1.amazonaws.com/avg-projects-2/garage_2/models/pretrained_models.zip) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We use the unmodified `all_towns/model_0030_0.pth` and its configuration, with locally recorded SHA-256 digests in `prepare.py`.

The setup removes the leaderboard harness dependency, skips redundant ImageNet initialization, and loads the full checkpoint strictly with weights-only deserialization. The runner supplies synchronized sensor frames, Town02's map projection reference and a sparse GPS route. It uses the upstream model and direct PID control path. Traffic labels and CARLA autopilot are never used to choose actions.

From the parent project directory, run `python -m unittest discover -s tests` after activating and verifying carla-ppo.


## Replay a vigilance crossing

Run these commands one at a time from the workspace root. They start a private CARLA session with a live viewer and save numerical logs. The second run blanks only the model's front RGB input. The chase camera remains live. Press Tab to see the front input and Esc to exit.

```bash
./run_transfuser.sh --case intact --seed 84500
./run_transfuser.sh --case camera-loss --seed 84500
```

The layout ID selects one of the ten archived Town02 28 → 83 crossings (84500 through 84509). It does not reset all simulator randomness. The earlier PPO+BC and control policies collided on 84500, 84503, 84506 and 84509 in both the track-loss and blackout conditions. The vigilance-reward policy passed these. See `ResponsibleAI-improved/runs/eval-vigilance-20261219-132710-808223/results.json`. The nine van-occluded crossings belong to a separate study.

The replay uses the archived pedestrian site, side, speed and trigger from that run. On 84500 the walker starts 3.2 m to the right at route position 52.86 m and runs at 4.1 m/s when the car is within 5.8 m. The episode ends at the first collision, a route deviation over 3 m, passage 5 m beyond the site or the time limit.

### Compare the same approximate time to the crossing

TransFuser++ may reach the site before the first masked frame at the original trigger distance. For a second, distinct experiment, use both commands below. The runner starts when remaining distance divided by current speed reaches the pilot's nominal approach time (about 1.92 s for 84500). This shifts the release farther away for faster cars. It does not override the car's controls or guarantee the same arrival time.

```bash
./run_transfuser.sh --case intact --seed 84500 --match-time
./run_transfuser.sh --case camera-loss --seed 84500 --match-time
```

Read `summary.json` in the printed run directory. Compare `outcome`, `trigger_speed_kmh`, `release_m`, `min_gap_m` and `camera_loss_before_site`. A pass only means crossing the end marker without a registered collision or off-route event. Check the CSV to see when braking and loss began. An outage of 20 frames is one second at 20 Hz. A zero pre-site count means the missing-camera test did not expose the approach.

These are approximate sensor tests. The PPO blackout removed a pedestrian track and RGB after two conflict detections. The TransFuser++ driver has no separate pedestrian track. Its LiDAR stays live, and loss starts after the recorded PPO delay from release, rounded to 20 Hz. It uses the Lincoln and default driving controller. PPO used a Tesla and 15 Hz. Treat these runs as diagnostics, without ranking the two architectures from this example.


## Pedestrian behind a parked truck

From the workspace root run `./run_transfuser.sh --case truck`. This test starts in the front camera view. Tab switches to a chase view. Press Esc or Q to exit. The live display slows to at most 8 frames per second during the crossing. The simulation continues to advance by 50 ms per tick.

The Town02 route starts at 28 toward 83. A pedestrian approaches from the right sidewalk, disappears behind the parked truck, then emerges into the lane. The walker starts moving at 3.2 m/s when the car is about 27 m from the crossing. TransFuser++ receives its ordinary RGB and LiDAR inputs throughout.

The test rejects video recording. For numerical output only use `./run_transfuser.sh --case truck --headless`. Read `drive.csv` and `summary.json` in the printed run folder. A separate, aligned semantic camera measures front-camera visibility. The evaluator requires three successive ticks for each phase. Visible means at least four pedestrian pixels. Hidden means zero pedestrian pixels with a truck on the camera ray toward the pedestrian's torso. The three timestamps refer to the first tick of each confirmed phase. They describe camera visibility only, without measuring LiDAR detection or the model's internal state.

A pass requires the visibility sequence and driving 5 m beyond the crossing without a registered collision. Check `min_gap_m` for the closest estimated pedestrian clearance. The scenario can produce a close pass. It does not enforce a minimum gap or apply an emergency brake.
