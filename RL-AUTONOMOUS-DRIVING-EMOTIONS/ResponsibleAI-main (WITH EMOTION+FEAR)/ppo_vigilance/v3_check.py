"""Scripted readiness checks, independent of learned weights."""
from datetime import datetime
import csv
from pathlib import Path

import torch

from run import OUTPUT
from v3_cases import FAMILIES, TRAIN, VALID, pair
from v3_env import open_drills
from v3_score import evaluate, write_json


def command_slow(env, obs):
    # Open-loop speed drop before the fixed lead trigger.
    return 0 if 18 <= env.unwrapped.steps < 25 else 2


def main():
    torch.set_num_threads(2)
    folder = OUTPUT / datetime.now().strftime("preflight-V3-%Y%m%d-%H%M%S-%f")
    folder.mkdir()
    print(folder)
    cases = [c for i, f in enumerate((*FAMILIES, "truck"))
             for c in pair(f, 400000 + i, TRAIN, 1)]
    with open_drills(folder, 2110) as env:
        cases += [c for level in [0, 2] for c in pair("lead", 400100+level, TRAIN, level)]
        env.verify_cleanup = True
        env.configure("B")
        trials = [evaluate(None, env, cases, folder / f"repeat-{n}", lambda e, o: 2)
                  for n in (1, 2)]
        errors = []
        for a, b in zip(*trials):
            for r in (a, b):
                if not r["exposed"] or (not r["hazard"] and r["status"] != "pass"):
                    errors.append((r["name"], "exposure or clear"))
                if r["family"] == "lead" and abs(r["initial_lead_mps"] - (6.8, 6.5, 6.2)[r["level"]]) > .4:
                    errors.append((r["name"], "lead speed", r["initial_lead_mps"]))
                if r["family"] != "truck" and abs(r["initial_speed_mps"] - 2*r["level"]) > .4:
                    errors.append((r["name"], "speed", r["initial_speed_mps"]))
            if a["status"] != b["status"] or a["site_m"] != b["site_m"]:
                errors.append((a["name"], "replay"))
            if abs((a["trigger"] or 0) - (b["trigger"] or 0)) > 2:
                errors.append((a["name"], "timing"))
        slow = evaluate(None, env, cases[:1], folder / "brake-check", command_slow)[0]
        with next((folder / "brake-check").glob("*.csv")).open() as f:
            trace = list(csv.DictReader(f))
        if not (slow["trigger"] > 25 and float(trace[25]["speed_mps"]) < float(trace[17]["speed_mps"])):
            errors.append("speed drop")
        # Short tracking interruption on an earlier approach allows detection to resume.
        gap = pair("gap", 400200, VALID, 0)[0]
        seen = evaluate(None, env, [gap], folder / "reappearance", lambda e,o: 1)[0]
        if seen["masked"] != gap.gap_ticks or not seen["reappear"]:
            errors.append("reappearance")
        write_json(folder / "checks.json", dict(errors=errors, replay_count=len(cases)*2,
                                               slow=slow, reappearance=seen))
        if errors:
            raise RuntimeError(errors)
        print("Scripted checks passed", folder)


if __name__ == "__main__":
    main()
