"""Compare frozen PPO+BC memory inputs using a fixed case manifest."""
import argparse
import json
import traceback
from hashlib import sha256
from pathlib import Path

import cv2
import torch

from carla_env.history import History
from config import FPS
from memory_adapter import SAVED_COLUMNS, load_columns
from memory_trials import Trial, episode
from ppo_baseline import BASELINE, load_policy
from run_common import Trace, environment, parser
from van_caution import VAN_CAUTION_M, VAN_CLASS, VAN_CONFIDENCE, VanDetector


def run_case(plan, case, phase, args, records_path, store, detector):
    recording = phase == "record"
    unrecorded = phase == "unrecorded"
    site = case["unrecorded" if unrecorded else "remembered"]
    args.route = site["route"]
    args.town, args.seed = case["town"], case["seed"]
    args.crossings, args.max_steps, args.roadside = 1, plan["max_steps"], True
    args.confirm_ticks = plan["record_confirm_ticks"] if recording else case["confirm_ticks"]
    args.schedule = ["parked"] if unrecorded else ["occluded"] if recording else ["occluded", "parked"]
    args.van_caution_camera = not recording
    args.model, args.history_columns = BASELINE, SAVED_COLUMNS
    args.training_method = "ppo_bc + saved history columns"
    args.study_phase, args.study_case = phase, case
    trigger_m = plan["record_trigger_m"] if recording else case["trigger_m"]
    speed_mps = plan["record_speed_mps"] if recording else case["speed_mps"]
    if recording:
        schedule = [("record", "runner", "record")]
    elif unrecorded:
        schedule = [("empty-unrecorded", "empty", arm) for arm in case["arms"]]
    else:
        schedule = [(condition, kind, arm) for condition, kind in
                    (("delayed-hazard", "runner"), ("empty-remembered", "empty"))
                    for arm in case["arms"]]
    if recording and store.exists():
        raise FileExistsError(f"Recording store already exists: {store}")

    torch.set_num_threads(2)
    reference, model = load_policy(BASELINE), load_policy(BASELINE)
    load_columns(model)
    rows = []
    with environment(args) as env, (args.output_dir / "steps.csv").open("w", newline="") as stream:
        trace = Trace(stream)
        for visit, (condition, kind, arm) in enumerate(schedule, 1):
            trial = Trial("repeat", kind, case["seed"], site["site_m"], "right", trigger_m, speed_mps)
            path = store if arm in ("record", "persistent") else None
            history = History(args.town, env.route, env.path.distance, store_path=path)
            route_risk = max((history.memory.get(key, 0) for key in history.keys), default=0.)
            metadata = dict(case=case["id"], seed=case["seed"], town=args.town,
                            route=list(args.route), condition=condition, memory_condition=arm,
                            planned_site_m=site["site_m"], route_risk_before=route_risk, visit=visit)
            reason = None
            if arm == "persistent":
                if not history.memory:
                    reason = "Acquisition did not produce a usable store"
                elif unrecorded and route_risk:
                    reason = "The control route contains a recorded segment"
                elif not unrecorded and not route_risk:
                    reason = "The store has no risk on the remembered route"
            if reason:
                row = dict(metadata, outcome="unavailable", error=reason)
            else:
                try:
                    row = episode(env, model, reference, history, trial, "C", visit, trace,
                                  save_memory=recording, memory_condition=arm,
                                  van_detector=detector if arm == "van-caution" else None)
                    row.update(metadata, final_progress_m=env.progress_m,
                               captured_encounters=len(history.encounters))
                except Exception as error:
                    traceback.print_exc()
                    row = dict(metadata, outcome="error", error=f"{type(error).__name__}: {error}")
            rows.append(row)
            print(json.dumps(row), flush=True)
            records_path.write_text(json.dumps(rows, indent=2) + "\n")
            stream.flush()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--case", required=True)
    cli.add_argument("--phase", choices=("record", "remembered", "unrecorded"), required=True)
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--output-dir", type=Path)
    opts = cli.parse_args()
    raw = opts.plan.read_bytes()
    if sha256(raw).hexdigest() != opts.plan_sha256:
        cli.error("The case plan fingerprint does not match")
    plan = json.loads(raw)
    if (plan["van_m"] != VAN_CAUTION_M or plan["fps"] != FPS
            or plan["detector"]["van_class"] != VAN_CLASS
            or plan["detector"]["van_confidence"] != VAN_CONFIDENCE):
        cli.error("The plan does not match the frozen detector and memory settings")
    case, = [case for case in plan["cases"] if case["id"] == opts.case]
    root = opts.plan.parent
    args = parser().parse_args([])
    args.port = opts.port
    args.output_dir = opts.output_dir or root / opts.phase / opts.case
    args.plan_sha256 = opts.plan_sha256
    detector = None
    if opts.phase != "record":
        model_file = root / "yolov8n-oiv7.onnx"
        if sha256(model_file.read_bytes()).hexdigest() != plan["detector"]["sha256"]:
            cli.error("The detector fingerprint does not match the case plan")
        cv2.setNumThreads(2)
        detector = VanDetector(model_file)
    store = root / "stores" / f'{case["seed"]}.json'
    run_case(plan, case, opts.phase, args, args.output_dir / "results.json", store, detector)


if __name__ == "__main__":
    main()
