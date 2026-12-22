"""Frozen V3 regression on the original nine development cases."""
import argparse
from datetime import datetime
from pathlib import Path
import json

import torch

from evaluate import mode_for, trial
from run import OUTPUT, session
from run_common import environment, parser
from v3 import reload
from v3_score import write_json

ROUTES = [((28, 83), [("clear", 71001), ("lead", 71002), ("lead-clear", 71002),
                     ("crossing", 71003), ("crossing-clear", 71003),
                     ("intact", 84500), ("blackout", 84500), ("truck", 71004)]),
          ((70, 11), [("signals", 71005)])]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--port", type=int, default=2110)
    opt = cli.parse_args()
    torch.set_num_threads(2)
    root = opt.run / datetime.now().strftime("regression-%Y%m%d-%H%M%S-%f")
    root.mkdir()
    print("Regression", root)
    results = []
    for v in ("B", "A"):
        checkpoint = (opt.run / v / "model.zip").resolve()
        model = reload(checkpoint, v, 204800)
        run_routes(model, v, checkpoint, root, opt.port, results)


def run_routes(model, v, checkpoint, root, port, results, *, reward_factory=None):
    model.policy.set_training_mode(False)
    for route, cases in ROUTES:
        args = parser().parse_args([])
        args.video = args.gui = False
        args.port, args.route, args.seed = port, route, cases[0][1]
        args.schedule = [mode_for(name) for name, _ in cases]
        args.crossings, args.vary_crossings, args.roadside = 1, True, True
        args.profile = model.training_profile
        args.checkpoint, args.training_steps = str(checkpoint), model.num_timesteps
        args.output_dir = root / f"{v}-{route[0]}"
        with (session(args) if v == "B" else environment(args)) as env:
            if reward_factory:
                env.unwrapped.reward_fn = reward_factory()
                record = args.output_dir / "run.json"
                write_json(record, dict(json.loads(record.read_text()), reward_version=model.training_reward))
            for name, seed in cases:
                result = trial(env, model, v, name, seed, args.output_dir / f"{name}.csv")
                print(json.dumps(result))
                results.append(result)
                write_json(root / "results.json", results)


if __name__ == "__main__":
    main()
