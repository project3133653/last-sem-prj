"""Check the reward arithmetic, decision timing and paired evaluation layouts."""
import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path
from types import SimpleNamespace

from config import FPS
from novel_reward_shaping import DefensiveVigilance, LAMBDA_EMOTIONAL, LAMBDA_FEAR


def verify(number, label, actual, expected):
    if not isclose(float(actual), expected, abs_tol=1e-7):
        raise ValueError(f"Step {number}, {label}, got {actual}, expected {expected}")


def audit(path):
    meta = json.loads((path / "run.json").read_text())
    weight = meta.get("vigilance_weight", 0.)
    history = DefensiveVigilance(FPS)
    lengths = Counter()
    previous = 0.
    sites = {}
    outcomes = Counter()
    exposures = Counter()
    with (path / "steps.csv").open() as stream:
        for number, r in enumerate(csv.DictReader(stream), 1):
            episode = int(r["journey"])
            if int(r["step"]) == 1:
                history.reset()
                previous = 0.
                sites[episode] = tuple(r[k] for k in ("seed", "site_m", "side", "trigger_m",
                                                      "walker_mps", "kind", "gap_ticks", "camera_loss"))
            lengths[episode] += 1
            if lengths[episode] != int(r["step"]):
                raise ValueError(f"Out-of-order step {number}")
            if r["assisted"] != "False" or r["override"] != "False" or r["target_kmh"] != r["requested_kmh"]:
                raise ValueError(f"Override at step {number}")
            if not history.unresolved and r.get("baseline_action", r["action"]) != r["action"]:
                raise ValueError(f"No history at changed action {number}")
            original = (float(r["base_reward"]) + LAMBDA_EMOTIONAL * float(r["emotional_reward"])
                        - LAMBDA_FEAR * float(r["fear_penalty"]))
            verify(number, "original", r["original_reward"], original)
            verify(number, "decision V", r["vigilance"], history.unresolved)
            verify(number, "memory", r["remembered_m"], history.remaining(previous))
            progress = float(r["progress_m"])
            term = history.adjustment(progress, float(r["speed_mps"]), float(r["laziness"]))
            verify(number, "adjustment", r["vigilance_term"], term)
            verify(number, "weight", r["vigilance_weight"], weight)
            verify(number, "reward", r["reward"], original + weight * term)
            traffic = SimpleNamespace(pedestrian_id=int(r["pedestrian_id"]), pedestrian_m=float(r["pedestrian_m"]))
            history.observe(traffic, progress, float(r["urgency"]), float(r["fear_penalty"]))
            verify(number, "next V", r["next_vigilance"], history.unresolved)
            if r["loss"] == "True":
                exposures[episode] += 1
            if r["outcome"] != "running":
                outcomes[r["outcome"]] += 1
            previous = progress
    if meta["training"]:
        if sum(lengths.values()) != meta["steps"]:
            raise ValueError("Training step count mismatch")
    else:
        rows = json.loads((path / "results.json").read_text())
        if len(rows) != len(lengths):
            raise ValueError("Episode count mismatch")
        width = len(meta["variants"])
        for i, row in enumerate(rows, 1):
            first = i - ((i - 1) % width)
            if (sites[i] != sites[first] or lengths[i] != row["steps"]
                    or exposures[i] != row["lost_ticks"] or row["arm"] != meta["variants"][(i-1) % width]):
                raise ValueError(f"Unmatched window {i}")
    print(path, sum(lengths.values()), "decisions", dict(outcomes), sum(exposures.values()), "lost frames")
    return sites


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    for root in parser.parse_args().paths:
        if (root / "plan.json").exists():
            control, shaped = (audit(root / arm) for arm in ("control", "shaped"))
            if any(control[k] != shaped[k] for k in control.keys() & shaped.keys()):
                raise ValueError("Training schedules differ")
        else:
            audit(root)
