"""Run the frozen van-caution protocol using warm CARLA sessions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
PLAN_SHA = "03334250c2fe853e1754cc5b706b675bbd6da16f85aaa0798141fc80472c5168"
TOWNS = ("Town01", "Town02", "Town03")
PHASES = {"record": ("record",), "replay": ("remembered", "unrecorded")}
EXPECTED = {"record": 1, "remembered": 6, "unrecorded": 3}


def read_plan():
    data = (ROOT / "cases.json").read_bytes()
    if sha256(data).hexdigest() != PLAN_SHA:
        raise ValueError("The fixed case manifest has changed")
    return json.loads(data)


def drives(case, phase):
    return ROOT / "drives" / case["id"] / phase


def attempts(case, phase):
    return sorted(drives(case, phase).glob("attempt-*"))


def read_rows(directory):
    try:
        return json.loads((directory / "results.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def complete(case, phase):
    return any(len(read_rows(directory)) == EXPECTED[phase] for directory in attempts(case, phase))


def pending(cases, stage):
    return [(case, phase) for case in cases for phase in PHASES[stage]
            if not complete(case, phase) and len(attempts(case, phase)) < 2]


def stored_file(case):
    return ROOT / "stores" / f'{case["seed"]}.json'


def recover_store(case):
    destination = stored_file(case)
    if not destination.exists():
        for directory in attempts(case, "record"):
            source = directory / "encounters.json"
            if len(read_rows(directory)) == 1 and source.is_file():
                destination.parent.mkdir(exist_ok=True)
                shutil.copy2(source, destination)
                break


def assigned(plan, town, shard):
    return [case for case in plan["cases"]
            if case["town"] == town and case["seed"] % 2 == shard]


def run_batch(plan, stage, town, shard, port, server_dir):
    import cv2
    from stable_baselines3.common.utils import set_random_seed
    from carla_env.simulator import simulator
    from run_common import CarlaRouteEnv, parser
    import van_caution_trials as study
    from van_caution import VanDetector

    cases = assigned(plan, town, shard)
    work = pending(cases, stage)
    if not work:
        return

    detector = None
    if stage == "replay":
        weights = ROOT / "yolov8n-oiv7.onnx"
        if sha256(weights.read_bytes()).hexdigest() != plan["detector"]["sha256"]:
            raise ValueError("The detector weights do not match the plan")
        cv2.setNumThreads(plan["detector_cpu_threads"])
        detector = VanDetector(weights)
    args = SimpleNamespace(port=port, output_dir=server_dir, town=town)
    with simulator(args) as (client, world):
        # Only the wall-clock RPC allowance changes with multiple hosted worlds.
        client.set_timeout(25.0)

        @contextmanager
        def warm_environment(env_args):
            output = env_args.output_dir
            output.mkdir(parents=True, exist_ok=False)
            env_args.scenario = env_args.schedule[0] if len(env_args.schedule) == 1 else "mixed"
            (output / "run.json").write_text(json.dumps(vars(env_args), indent=2, default=str) + "\n")
            set_random_seed(env_args.seed)
            env = CarlaRouteEnv(client, world, env_args)
            try:
                yield env
            finally:
                env.close()

        study.environment = warm_environment
        for case, phase in work:
            recover_store(case)
            output = drives(case, phase) / f"attempt-{len(attempts(case, phase)) + 1}"
            env_args = parser().parse_args([])
            env_args.port = port
            env_args.output_dir = output
            env_args.plan_sha256 = PLAN_SHA
            store = output / "encounters.json" if phase == "record" else stored_file(case)
            print(f'START {case["id"]} {phase} {output.name}', flush=True)
            study.run_case(plan, case, phase, env_args, output / "results.json", store, detector)
            if phase == "record":
                recover_store(case)
            print(f'END {case["id"]} {phase} {output.name}', flush=True)


def clear_orphan(server_dir):
    prefix = str(server_dir.resolve()) + "/"
    for path in Path("/proc").glob("[0-9]*/exe"):
        try:
            target = os.readlink(path)
            if target.startswith(prefix) and target.endswith("/CarlaUE4-Linux-Shipping"):
                os.kill(int(path.parent.name), signal.SIGKILL)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue


def supervisor(plan):
    def run_shard(stage, town, shard):
        cases = assigned(plan, town, shard)
        failures_before_work = 0
        round_number = 0
        while work := pending(cases, stage):
            round_number += 1
            port = 2610 + 200 * TOWNS.index(town) + 80 * shard + 4 * (round_number - 1)
            if stage == "replay":
                port += 40
            server_dir = ROOT / "servers" / f"{stage}-{town}-{shard}-{round_number}"
            server_dir.mkdir(parents=True, exist_ok=True)
            log = server_dir / "batch.log"
            before = sum(len(attempts(case, phase)) for case, phase in work)
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", stage,
                   town, str(shard), str(port), str(server_dir)]
            with log.open("w") as stream:
                process = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
            event = dict(stage=stage, town=town, shard=shard, attempt=round_number,
                         port=port, exit_code=process.returncode, log=str(log.relative_to(ROOT)))
            (server_dir / "status.json").write_text(json.dumps(event, indent=2) + "\n")
            print(json.dumps(event), flush=True)
            if process.returncode:
                clear_orphan(server_dir)
            after = sum(len(attempts(case, phase)) for case, phase in work)
            failures_before_work = failures_before_work + 1 if after == before else 0
            if failures_before_work >= 2:
                break

    with ThreadPoolExecutor(max_workers=2) as pool:
        for stage in PHASES:
            tasks = [pool.submit(run_shard, stage, town, shard)
                     for town in TOWNS for shard in (0, 1)]
            for task in tasks:
                task.result()
    print("Workers complete", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", nargs=5, metavar=("STAGE", "TOWN", "SHARD", "PORT", "SERVER_DIR"))
    opts = cli.parse_args()
    plan = read_plan()
    if opts.worker:
        stage, town, shard, port, server_dir = opts.worker
        run_batch(plan, stage, town, int(shard), int(port), Path(server_dir))
    else:
        supervisor(plan)


if __name__ == "__main__":
    main()
