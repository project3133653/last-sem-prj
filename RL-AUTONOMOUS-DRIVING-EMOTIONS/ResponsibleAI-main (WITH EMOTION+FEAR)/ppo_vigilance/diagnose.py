"""Diagnose revised Model B on fixed observations and in live, unassisted replays."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import mode_for, trial
from ppo_baseline import load_policy
from run import OUTPUT, session
from run_common import parser

CASES = [("lead", 71002), ("crossing", 71003), ("intact", 84500),
         ("blackout", 84500), ("truck", 71004), ("clear", 71001),
         ("lead-clear", 71002)]
ACTIONS = ("stop", "slow", "go")


def intervention(traffic, name):
    """Change selected policy inputs only, keeping the original observations intact."""
    x = traffic.copy()
    if name in ("zero", "half", "one"):
        x[..., 12] = {"zero": 0., "half": .5, "one": 1.}[name]
    elif name == "no_danger":
        x[..., 11] = 0.
    elif name == "no_roadside":
        x[..., 6] = np.where(x[..., 5] == 0, 1., x[..., 6])
    elif name == "no_signal":
        x[..., 7:11] = (0., 0., 1., 1.)
    elif name == "no_hazard":
        x[..., :7] = (0., 1., 0., 0., 1., 0., 1.)
        x[..., 11] = 0.
    elif name != "actual":
        raise ValueError(name)
    return x


class Driver:
    def __init__(self, policy, setting):
        self.policy = policy
        self.setting = setting
        self.samples = []

    def predict(self, obs, deterministic):
        inputs = dict(obs, traffic=intervention(obs["traffic"], self.setting))
        if self.setting == "actual":
            self.samples.append({key: value.copy() for key, value in inputs.items()})
        return self.policy.predict(inputs, deterministic=deterministic)


@torch.inference_mode()
def evaluate_inputs(models, samples, steps, path):
    batch = {key: np.stack([obs[key] for obs in samples]) for key in samples[0]}
    x = batch["traffic"]
    assert len(steps) == len(x) and np.all(x[:, 13] == 0)
    np.testing.assert_allclose(x[:, 12], [float(r["vigilance"]) for r in steps], atol=1e-6)
    columns = {"step": np.arange(1, len(x)+1), "v": x[:, 12], "danger": x[:, 11]}
    for stage, model in models.items():
        tests = ["actual", "zero"]
        if stage == "mixed":
            tests += ["half", "one", "no_danger", "no_roadside", "no_signal", "no_hazard"]
        for test in tests:
            data = dict(batch, traffic=intervention(x, test))
            tensor, _ = model.policy.obs_to_tensor(data)
            probs = model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()
            np.testing.assert_allclose(probs.sum(axis=1), 1., atol=1e-6)
            for j, action in enumerate(ACTIONS):
                columns[f"{stage}_{test}_{action}"] = probs[:, j]
            if stage == "mixed" and test == "actual":
                np.testing.assert_array_equal(probs.argmax(1), [int(r["action"]) for r in steps])
                columns["critic"] = model.policy.predict_values(tensor).cpu().numpy().ravel()
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_dir", type=Path)
    cli.add_argument("--port", type=int, default=2110)
    options = cli.parse_args()
    torch.set_num_threads(2)
    run = options.run_dir.resolve()
    plan = json.loads((run / "plan.json").read_text())
    if plan.get("profile") != "revised" or plan["variant"] != "B":
        cli.error("Expected a revised B run")
    models = {}
    expected = 0
    for stage in plan["stages"]:
        name = stage["name"]
        expected += stage["steps"]
        folder = run if name == "mixed" else run / name
        model = load_policy(folder / "model.zip", resume=True)
        if (model.training_profile != "revised" or model.observation_variant != "B"
                or model.num_timesteps != expected):
            raise ValueError(f"Unexpected checkpoint for {name}")
        model.policy.set_training_mode(False)
        models[name] = model
    root = OUTPUT / f"diagnosis-B-{datetime.now():%Y%m%d-%H%M%S-%f}"
    root.mkdir()
    print("Output", root)
    args = parser().parse_args([])
    args.port, args.route, args.seed = options.port, (28, 83), 71001
    args.schedule = [mode_for(name) for name, _ in CASES]
    args.output_dir = root / "replay"
    args.crossings, args.vary_crossings, args.roadside = 1, True, True
    args.checkpoint = str(run / "model.zip")
    args.training_steps = expected
    args.stage_steps = {k: model.num_timesteps for k, model in models.items()}
    args.interventions = ["actual", "zero"]
    results = []
    with session(args) as env:
        for name, seed in CASES:
            for setting in ("actual", "zero"):
                path = args.output_dir / f"{name}-{setting}.csv"
                driver = Driver(models["mixed"], setting)
                result = trial(env, driver, "B", name, seed, path)
                result["policy_input"] = setting
                result["peak_history"] = result.pop("peak_v")
                result["peak_policy_v"] = result["peak_history"] if setting == "actual" else 0.
                if setting == "actual":
                    with path.open() as file:
                        steps = list(csv.DictReader(file))
                    evaluate_inputs(models, driver.samples, steps, root / f"{name}-probabilities.csv")
                results.append(result)
                (root / "results.json").write_text(json.dumps(results, indent=2))
                print(name, setting, result["outcome"], result["steps"], result["red"])


if __name__ == "__main__":
    main()
