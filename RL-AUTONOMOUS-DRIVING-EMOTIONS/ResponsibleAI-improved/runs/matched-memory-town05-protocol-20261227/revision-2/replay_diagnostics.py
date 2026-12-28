"""Reproduce four archived Town05 drives and record observer-only evidence."""
import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import drive as evaluation
from bc_earlier_stop import StopCheckEnv
from carla_env.occlusion import projected_box
from diagnose_85211 import DiagnosticCar, DiagnosticEnv
from carla_env.simulator import simulator

SELECTED = (13, 33, 77, 78)
ARCHIVE = evaluation.ROOT / "execution"


class TraceEnv(StopCheckEnv):
    def __init__(self, *args):
        super().__init__(*args)
        self.output = None

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.frames_absent = 0
        self.track_seen = False
        self.previously_observed = False
        self.observe_only({}, self.recovery.confirmed, None)
        return obs, info

    def step(self, action):
        before = {key: asdict(value) for key, value in self.recovery.pending.items()}
        confirmed = self.recovery.confirmed
        obs, reward, done, timeout, info = super().step(action)
        self.observe_only(before, confirmed, info)
        return obs, reward, done, timeout, info

    def observe_only(self, before, confirmed, info):
        # Consume diagnostic results after the original controller and sensors.
        # Append the exact projection used for associating segmentation pixels.
        saved = self.output
        rows = []
        self.output = SimpleNamespace(write=lambda line: rows.append(json.loads(line)))
        try:
            DiagnosticEnv.record_frame(self, before, confirmed, info)
        finally:
            self.output = saved
        row, = rows
        car = self.unwrapped
        walker = car.scenario.crossings[0].walker
        camera = car.instance_sensor.get_transform()
        inverse = camera.get_inverse_matrix()
        vertices = walker.bounding_box.get_world_vertices(walker.get_transform())
        height, width = car.diagnostic_mask.shape[:2]
        box = projected_box(vertices, inverse, width, height)
        depths = np.array([[v.x, v.y, v.z, 1.] for v in vertices]) @ np.asarray(inverse)[0]
        actor_xy = np.array([walker.get_location().x, walker.get_location().y])
        _, route_m, lateral_m = car.path.project(actor_xy, count=len(car.route))
        row.update(visibility_projection_box=box, min_camera_depth_m=float(depths.min()),
                   max_camera_depth_m=float(depths.max()), mover_speed_mps=walker.get_velocity().length(),
                   walker_lateral_m_gt=lateral_m, walker_projected_route_m_gt=route_m,
                   conflict_cue=bool(car.traffic.pedestrian_id))
        saved.write(json.dumps(row, allow_nan=False) + "\n")


def run_one(plan, row, output, port):
    observer_path = output / f"run-{int(row['run']):02d}-sensing.jsonl"
    with observer_path.open("x", buffering=1) as stream:
        def wrap(*args):
            env = TraceEnv(*args)
            env.output = stream
            return env
        with patch.object(evaluation, "MemoryCar", DiagnosticCar), patch.object(evaluation, "StopCheckEnv", wrap):
            evaluation.worker(plan, row, output, port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=28320)
    parser.add_argument("--run", type=int, choices=SELECTED)
    args = parser.parse_args()
    plan, rows = evaluation.inputs()
    output = args.output.resolve()
    if args.run:
        run_one(plan, rows[args.run - 1], output, args.port)
        return
    before = evaluation.fingerprints()
    archived = json.loads((ARCHIVE / "fingerprints-after.json").read_text())
    assert before == archived
    originals = [ARCHIVE / f"{n:02d}" / "result.json" for n in SELECTED]
    store = ARCHIVE / "exposure-R7-on.json"
    checksums = {str(p): evaluation.fingerprint(p) for p in [*originals, store]}
    output.mkdir()
    shutil.copyfile(store, output / store.name)
    assert evaluation.fingerprint(output / store.name) == checksums[str(store)]
    evaluation.dump(output / "replay-plan.json", dict(
        original_runs=[rows[n - 1] for n in SELECTED], source_checksums=checksums,
        protected_files=before, video=False, observer_only=True))
    with simulator(SimpleNamespace(town="Town05", port=args.port, output_dir=output)):
        for n in SELECTED:
            with (output / f"drive-{n:02d}.log").open("x") as log:
                proc = subprocess.run(
                    [sys.executable, "-u", __file__, "--port", str(args.port),
                     "--output", str(output), "--run", str(n)],
                    stdout=log, stderr=subprocess.STDOUT, timeout=1200, check=False)
            if proc.returncode:
                print(f"Run {n} worker exited {proc.returncode}", flush=True)
            out = output / f"{n:02d}" / "result.json"
            state = json.loads(out.read_text()) if out.exists() else {}
            print(n, state.get("outcome"), state.get("steps"), state.get("invalid_reason"), flush=True)
    assert before == evaluation.fingerprints()
    assert all(evaluation.fingerprint(Path(p)) == digest for p, digest in checksums.items())
    assert evaluation.fingerprint(output / store.name) == checksums[str(store)]
    evaluation.dump(output / "verified.json", dict(
        reported_runs=list(SELECTED), protected_files_match=True, archived_inputs_match=True))


if __name__ == "__main__":
    main()
