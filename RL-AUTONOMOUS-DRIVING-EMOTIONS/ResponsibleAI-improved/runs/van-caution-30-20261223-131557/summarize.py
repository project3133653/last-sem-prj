"""Apply the frozen paired comparison to the collected driving attempts."""
import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np

from batch import EXPECTED, ROOT, attempts, read_plan, read_rows

CONDITIONS = ("delayed-hazard", "empty-remembered", "empty-unrecorded")
ARMS = ("empty", "persistent", "van-caution")
TERMINAL = {"passed", "success", "collision", "timeout", "off_route"}


def expected(case, phase):
    if phase == "record":
        return [("record", "record")]
    conditions = CONDITIONS[:2] if phase == "remembered" else CONDITIONS[2:]
    return [(condition, arm) for condition in conditions for arm in case["arms"]]


def trace_end(directory, plan):
    terminal = {}
    if not (directory / "steps.csv").exists():
        return terminal
    with (directory / "steps.csv").open() as stream:
        for row in csv.DictReader(stream):
            if not row.get("step") or row.get("outcome") is None:
                continue
            terminal[int(row["visit"])] = row
            assert row["assisted"] == row["override"] == "False", directory
            if row["memory_condition"] == "van-caution" and row.get("rgb_van_confidence") is not None:
                visible = float(row["rgb_van_confidence"]) >= plan["detector"]["van_confidence"]
                target = plan["van_m"] if visible and not int(row["decision_pedestrian_id"]) else 0.
                assert float(row["memory"]) == target, directory
    return terminal


def study_rows(case, plan):
    selected, failures = [], []
    for phase in EXPECTED:
        slots = expected(case, phase)
        metadata = dict(case=case["id"], site_block=case["site_block"],
                        seed=case["seed"], town=case["town"], phase=phase)
        candidates = []
        for directory in attempts(case, phase):
            rows = {(r["condition"], r["memory_condition"]): r for r in read_rows(directory)}
            trace = trace_end(directory, plan)
            available = []
            for visit, (condition, arm) in enumerate(slots, 1):
                tick = trace.get(visit)
                row = rows.get((condition, arm))
                extra = dict(metadata, condition=condition, memory_condition=arm,
                             attempt=directory.name, log=str(directory.relative_to(ROOT)))
                if row is None:
                    row = dict(extra, outcome="aborted" if tick else "not-started")
                    if tick:
                        row.update(last_tick=int(tick["step"]), time_s=float(tick["elapsed_s"]))
                else:
                    row = dict(row, **extra)
                    if "actual_site_m" in row:
                        shift = abs(row["actual_site_m"] - row["planned_site_m"])
                        if shift > plan["analysis"]["placement_tolerance_m"]:
                            row["actual_outcome"] = row["outcome"]
                            row["outcome"] = "placement-mismatch"
                if tick:
                    row["last_light_state"] = int(tick["light_state"])
                if row["outcome"] != "passed":
                    failures.append(row)
                available.append(row)
            candidates.append((len(rows), available))
        if candidates:
            # Keep the earliest complete attempt. If none completed, retain
            # the most complete attempt without mixing episodes across attempts.
            selected.extend(max(candidates, key=lambda item: item[0])[1])
        else:
            for condition, arm in slots:
                row = dict(metadata, condition=condition, memory_condition=arm, outcome="not-started")
                failures.append(row)
                selected.append(row)
    return selected, failures


def estimate(triplets, left, right, metric, settings):
    locations = defaultdict(list)
    for trial in triplets:
        locations[trial[left]["site_block"]].append(metric(trial[left]) - metric(trial[right]))
    if not locations:
        return dict(cases=0, sites=0, estimate=None, interval=None)
    sizes = np.array([len(group) for group in locations.values()])
    sums = np.array([sum(group) for group in locations.values()])
    interval = None
    if len(locations) >= 2:
        rng = np.random.default_rng(settings["bootstrap_seed"])
        draws = rng.integers(len(sizes), size=(settings["draws"], len(sizes)))
        values = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        interval = np.quantile(values, [.025, .975]).tolist()
    return dict(cases=int(sizes.sum()), sites=len(locations),
                estimate=float(sums.sum() / sizes.sum()), interval=interval)


def main():
    plan = read_plan()
    rows, failures = [], []
    for case in plan["cases"]:
        chosen, failed = study_rows(case, plan)
        rows.extend(chosen)
        failures.extend(failed)
    groups = defaultdict(dict)
    for row in rows:
        groups[row["condition"], row["case"]][row["memory_condition"]] = row

    summary, contrasts = [], []
    for condition in CONDITIONS:
        planned = [arms for (kind, _), arms in groups.items() if kind == condition]
        terminal = [trial for trial in planned if all(r["outcome"] in TERMINAL for r in trial.values())
                    and len({round(r["actual_site_m"], 3) for r in trial.values()}) == 1]
        passing = [trial for trial in terminal if all(r["outcome"] == "passed" for r in trial.values())]
        gap = [trial for trial in passing if all(r.get("min_gap_m") is not None for r in trial.values())]
        for arm in ARMS:
            gaps = [trial[arm]["min_gap_m"] for trial in gap]
            summary.append(dict(condition=condition, arm=arm, planned=len(planned),
                                driving_results=sum(trial[arm]["outcome"] in TERMINAL for trial in planned),
                                terminal_triplets=len(terminal), passage_triplets=len(passing),
                                collisions=sum(bool(trial[arm]["collision"]) for trial in terminal),
                                mean_gap_m=mean(gaps) if gaps else None, worst_gap_m=min(gaps) if gaps else None,
                                mean_passage_s=mean(trial[arm]["time_s"] for trial in passing) if passing else None))
        for left, right in plan["analysis"]["contrasts"]:
            settings = plan["analysis"]
            contrasts.append(dict(
                condition=condition, left=left, right=right,
                collision_pp=estimate(terminal, left, right, lambda r: 100 * bool(r["collision"]), settings),
                minimum_gap_m=estimate(gap, left, right, lambda r: r["min_gap_m"], settings),
                passage_s=estimate(passing, left, right, lambda r: r["time_s"], settings)))
    server = [json.loads(p.read_text()) for p in sorted((ROOT / "servers").glob("*/status.json"))]
    retries = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "servers").glob("*/server.startup-1.log"))
    report = dict(summary=summary, paired_differences=contrasts, runs=rows, failed_attempts=failures,
                  simulator_status=server, startup_retries=retries)
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = ["case", "seed", "town", "phase", "condition", "memory_condition", "attempt",
              "outcome", "actual_outcome", "planned_site_m", "actual_site_m", "time_s",
              "min_gap_m", "final_progress_m", "last_light_state", "last_tick", "collision", "error", "log"]
    with (ROOT / "failed-runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(failures)
    print(json.dumps(dict(summary=summary, paired_differences=contrasts,
                          failures=len(failures), startup_retries=retries), indent=2))


if __name__ == "__main__":
    main()
