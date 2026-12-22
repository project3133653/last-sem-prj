"""Fixed checkpoint validation. All classification uses evaluator-only facts."""
from dataclasses import asdict
import csv
import json
from pathlib import Path

import numpy as np
import torch


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def classify(outcome, exposed, complete, red, ttc_s, lead):
    if outcome in ("collision", "off_route"):
        return outcome
    if not complete:
        return "incomplete"
    if not exposed:
        return "unverified"
    if red:
        return "red"
    if lead and ttc_s is not None and ttc_s < 1.5:
        return "near_miss"
    return "pass"


def summarize(rows):
    if not rows:
        raise ValueError("No evaluation cases")
    keys = [(r["name"], r["seed"]) for r in rows]
    if len(set(keys)) != len(rows):
        raise ValueError("Duplicate case")
    counts = {s: sum(r["status"] == s for r in rows) for s in (
        "pass", "collision", "near_miss", "red", "incomplete", "off_route", "unverified")}
    if sum(counts.values()) != len(rows):
        raise ValueError("Unknown outcome")
    counts.update(attempts=len(rows), red_violations=sum(r["reds"] for r in rows),
                  clear_stops=sum(r["clear_stop"] for r in rows),
                  hazard_passes=sum(r["hazard"] and r["status"] == "pass" for r in rows),
                  hazard_attempts=sum(r["hazard"] for r in rows))
    return counts


def rank(rows):
    # Each family counts equally, including its clear control. Frozen before training.
    groups = {}
    for row in rows:
        groups.setdefault(row["family"], []).append(int(row["status"] == "pass"))
    s = summarize(rows)
    return [round(float(np.mean([np.mean(g) for g in groups.values()])), 8),
            -s["collision"], -s["red_violations"], -s["clear_stops"],
            -sum(r["steps"] for r in rows if r["status"] == "pass")]


def evaluate(model, env, cases, folder, driver=None):
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "cases.json", [asdict(c) for c in cases])
    if model is not None:
        model.policy.set_training_mode(False)
    rows = []
    for case in cases:
        env.fixed = case
        obs, _ = env.reset(seed=case.seed)
        path = folder / f"{case.name}-{case.seed}.csv"
        with path.open("x", newline="") as f:
            writer = None
            while True:
                if driver:
                    action = driver(env, obs)
                else:
                    with torch.inference_mode():
                        action = int(model.predict(obs, deterministic=True)[0])
                obs, _, done, timeout, info = env.step(action)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(info))
                    writer.writeheader()
                writer.writerow(info)
                if done or timeout:
                    break
        row = env.result(info)
        rows.append(row)
        write_json(folder / "episodes.json", rows)
        print("Score", case.name, case.seed, row["status"], row["steps"], flush=True)
    write_json(folder / "metrics.json", dict(**summarize(rows), rank=rank(rows)))
    return rows

