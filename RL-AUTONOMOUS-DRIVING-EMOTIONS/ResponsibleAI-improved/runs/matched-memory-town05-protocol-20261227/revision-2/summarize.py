"""Audit all scheduled drives and compute the frozen Town05 paired contrasts."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from math import atan2, cos, degrees, radians, sin
from pathlib import Path
from statistics import mean

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
FPS = 15
WALK_TICKS = round(FPS * 8.5 / 4.1)
MOTION_TOL_M = .01
DECISIONS = ("policy_action", "recovery_action", "recovery_cap", "recovery_phase",
             "command_throttle", "command_brake", "target_kmh", "steer")
MEASURES = ("brake_onset_s", "brake_upstream_m", "brake_speed_mps", "min_gap_m",
            "passage_s", "first_visible_tick", "first_detection_tick")


def read_json(path):
    return json.loads(path.read_text())


def load_trace(folder):
    trace = folder / "ticks.jsonl"
    with trace.open() as f:
        return {row["tick"]: row for line in f if (row := json.loads(line))}


def hull(points):
    return cv2.convexHull(np.asarray(points, dtype=np.float32))


def corners(pose, box):
    a = radians(pose[3])
    b = radians(box["yaw"])
    ego = np.array([[cos(a), -sin(a)], [sin(a), cos(a)]])
    relative = np.array([[cos(b), -sin(b)], [sin(b), cos(b)]])
    x, y = box["extent"][:2]
    vertices = np.array([[-x, -y], [-x, y], [x, y], [x, -y]])
    return vertices @ relative.T @ ego.T + np.asarray(box["center"][:2]) @ ego.T + pose[:2]


def path_pose(progress, xy, distances):
    i = int(np.clip(np.searchsorted(distances, progress, side="right") - 1, 0, len(xy) - 2))
    direction = (xy[i + 1] - xy[i]) / (distances[i + 1] - distances[i])
    point = xy[i] + (progress - distances[i]) * direction
    return point, degrees(atan2(direction[1], direction[0]))


def conflict(run, trace, geo):
    if not run["trigger_tick"]:
        return "empty"
    if (run.get("collision_type") or "").startswith("walker."):
        return "possible conflict"
    start = int(run["trigger_tick"])
    release = run.get("release_pose")
    if release is None:
        if run.get("actual_trigger_tick") == start and run.get("passage_s") is not None:
            if run["passage_s"] * FPS < start:
                return "passed before trigger"
        return "unclassifiable"
    start_s = release["ego_progress_m"]
    end = start + WALK_TICKS
    walker = [trace.get(k, {}).get("walker_pose") for k in range(start, end + 1)]
    if geo is None or not all(p is not None for p in walker):
        return "unclassifiable"
    box = geo["ego_box"]
    if start_s - abs(box["center"][0]) - box["extent"][0] > geo["site_m"]:
        return "passed before trigger"
    xy, distances = np.asarray(geo["route"]), np.asarray(geo["distance"])
    point0, yaw0 = path_pose(start_s, xy, distances)
    delta = np.asarray(release["ego_pose"][:2]) - point0
    heading_offset = release["ego_pose"][3] - yaw0
    speed = release["ego_speed_mps"]
    old_ego = old_walker = None
    # Interpolate between snapshots and sweep each short interval.
    for i in range(4 * WALK_TICKS + 1):
        frame = i / 4
        ix = min(int(frame), WALK_TICKS - 1)
        fraction = frame - ix
        a, b = np.array(walker[ix]), np.array(walker[ix + 1])
        b[3] = a[3] + (b[3] - a[3] + 180) % 360 - 180
        walker_pose = a + fraction * (b - a)
        point, heading = path_pose(start_s + speed * frame / FPS, xy, distances)
        ego = corners([*(point + delta), 0, heading + heading_offset], box)
        ped = corners(walker_pose, geo["walker_box"])
        if old_ego is None:
            ep, pp = hull(ego), hull(ped)
        else:
            ep, pp = hull([*old_ego, *ego]), hull([*old_walker, *ped])
        area, _ = cv2.intersectConvexConvex(ep, pp)
        if area > 0:
            return "possible conflict"
        old_ego, old_walker = ego, ped
    return "no conflict"


def motion(a, b, x, y):
    if not a["trigger_tick"]:
        same = not any(row.get("walker_pose") for row in [*x.values(), *y.values()])
        return dict(motion="empty" if same else "walker in empty visit")
    start = int(a["trigger_tick"])
    if a.get("actual_trigger_tick") != start or b.get("actual_trigger_tick") != start:
        return dict(motion="missing or different release")
    x, y = [{k: v for k, v in t.items() if v.get("walker_pose")} for t in (x, y)]
    shared = sorted(x.keys() & y.keys())
    if not shared:
        return dict(motion="no common walker frames")
    positions = {k: float(np.linalg.norm(np.asarray(x[k]["walker_pose"][:3]) -
                                        np.asarray(y[k]["walker_pose"][:3]))) for k in shared}
    onsets = [next((k for k in sorted(t) if t[k]["walker_speed_mps"] > .1), None) for t in (x, y)]
    first_mismatch = next((k for k in shared if positions[k] > MOTION_TOL_M), None)
    complete = set(range(start, start + WALK_TICKS + 1)) <= set(shared)
    if first_mismatch is not None or onsets[0] != onsets[1]:
        status = "mismatch"
    elif complete:
        status = "matched"
    else:
        status = "incomplete"
    return dict(motion=status, motion_first_mismatch_tick=first_mismatch,
                motion_max_position_delta_m=max(positions.values()),
                motion_common_ticks=len(shared), motion_last_shared_tick=shared[-1],
                motion_off_onset_tick=onsets[0], motion_on_onset_tick=onsets[1],
                motion_verified_complete=complete)


def parity(a, b):
    a = {k: r for k, r in a.items() if "policy_action" in r}
    b = {k: r for k, r in b.items() if "policy_action" in r}
    result = dict(decision_ticks_off=len(a), decision_ticks_on=len(b))
    if not a or not b:
        return dict(result, parity="unverified")
    if any(r["M"] for r in [*a.values(), *b.values()]):
        return dict(result, parity="nonzero M")
    discrete = set(DECISIONS[:4])
    mismatches = []
    for k in sorted(a.keys() & b.keys()):
        fields = [key for key in DECISIONS if
                  (a[k][key] != b[k][key] if key in discrete else abs(a[k][key] - b[k][key]) > 1e-4)]
        if fields:
            mismatches.append((k, fields))
    return dict(result, decision_mismatch_ticks=len(mismatches),
                first_decision_mismatch=mismatches[0] if mismatches else None,
                parity="mismatch" if mismatches or a.keys() != b.keys() else "matched")


def make_pairs(drives, trace):
    grouped = defaultdict(dict)
    for run in drives:
        grouped[(run["site"], run["visit"], run["trigger_tick"])][run["store"]] = run
    pairs = []
    for (site, visit, trigger), arms in grouped.items():
        a, b = arms["off"], arms["on"]
        x, y = trace[a["run"]], trace[b["run"]]
        pair = dict(site=site, road=int(a["road"]), visit=visit, trigger_tick=trigger or None,
                    off_run=int(a["run"]), on_run=int(b["run"]),
                    off_outcome=a.get("outcome"), on_outcome=b.get("outcome"),
                    off_conflict=a["conflict"], on_conflict=b["conflict"],
                    off_collision=bool(a.get("collision")), on_collision=bool(b.get("collision")),
                    added_collision=bool(b.get("collision")) and not a.get("collision"),
                    added_timeout=b.get("outcome") == "timeout" and a.get("outcome") != "timeout",
                    off_invalid=a.get("invalid_reason"), on_invalid=b.get("invalid_reason"))
        pair.update(motion(a, b, x, y))
        if site.startswith("U") or visit == "exposure":
            pair.update(parity(x, y))
        for key in MEASURES:
            u, v = a.get(key), b.get(key)
            pair["delta_" + key] = v - u if u is not None and v is not None else None
            if key in ("min_gap_m", "brake_onset_s"):
                pair[key + "_availability"] = ("paired" if u is not None and v is not None else
                                               "off only" if u is not None else "on only" if v is not None else "neither")
        pairs.append(pair)
    return pairs


def exposure_review(pairs, drives):
    by_run = {int(run["run"]): run for run in drives}
    checks = {}
    for p in pairs:
        if p["visit"] != "exposure":
            continue
        off, on = by_run[p["off_run"]], by_run[p["on_run"]]
        reasons = []
        for name, run in (("off", off), ("on", on)):
            if not run.get("recorded_M"):
                reasons.append(f"{name}: no positive risk recorded for the intended segment")
            keys = run.get("recorded_segments") or []
            if any(key != run.get("intended_segment") for key in keys):
                reasons.append(f"{name}: recorded an unexpected segment")
            if run.get("invalid_reason"):
                reasons.append(f'{name}: {run["invalid_reason"]}')
        if abs((on.get("recorded_M") or 0.) - (off.get("recorded_M") or 0.)) > 1e-4:
            reasons.append("Exposure arms recorded different risk")
        if p["motion"] != "matched" or p.get("parity") != "matched":
            reasons.append(f'Exposure mismatch or incomplete verification ({p["motion"]}; {p.get("parity")})')
        checks[p["site"]] = dict(off_M=off.get("recorded_M"), on_M=on.get("recorded_M"),
                                reason="; ".join(reasons) or None)
    return checks


def validate_pairs(pairs, exposure):
    for p in pairs:
        problems = [p[k] for k in ("off_invalid", "on_invalid") if p[k]]
        if p["motion"] not in ("matched", "empty"):
            problems.append(p["motion"])
        if p.get("parity") not in ("matched", None):
            problems.append("empty-store decision parity " + p["parity"])
        if p["visit"] != "empty" and "unclassifiable" in (p["off_conflict"], p["on_conflict"]):
            problems.append("unclassifiable conflict")
        if p["site"] in exposure and exposure[p["site"]]["reason"]:
            problems.append("invalid exposure memory")
        p["invalid_reason"] = "; ".join(problems) or None


def aggregate(pairs):
    valid = [p for p in pairs if not p["invalid_reason"]]
    data = dict(pairs=len(pairs), valid_pairs=len(valid), sites=len({p["site"] for p in pairs}),
                valid_sites=len({p["site"] for p in valid}),
                conflicts={" | ".join(k): n for k, n in Counter(
                    (p["off_conflict"], p["on_conflict"]) for p in pairs).items()},
                off_collisions=sum(p["off_collision"] for p in pairs),
                on_collisions=sum(p["on_collision"] for p in pairs),
                off_timeouts=sum(p["off_outcome"] == "timeout" for p in pairs),
                on_timeouts=sum(p["on_outcome"] == "timeout" for p in pairs),
                added_collisions=sum(p["added_collision"] for p in pairs),
                added_timeouts=sum(p["added_timeout"] for p in pairs))
    for key in MEASURES:
        values = defaultdict(list)
        for p in valid:
            delta = p["delta_" + key]
            if delta is not None:
                values[p["site"]].append(delta)
        per_site = [mean(items) for items in values.values()]
        data[key] = dict(mean=mean(per_site) if per_site else None,
                         pairs=sum(map(len, values.values())), sites=len(per_site),
                         signs=dict(Counter("negative" if k < 0 else "positive" if k > 0 else "zero" for k in per_site)))
        if key in ("brake_onset_s", "min_gap_m"):
            data[key]["availability"] = dict(Counter(p[key + "_availability"] for p in valid))
    return data


def criteria(stats):
    brake, gap = (stats[key]["mean"] for key in ("brake_onset_s", "min_gap_m"))
    if brake is None or gap is None:
        return "inconclusive"
    return "pass" if (brake <= -.5 or gap >= .5) and brake <= .5 and gap >= -.5 else "fail"


def csv_out(path, data):
    keys = list(dict.fromkeys(key for row in data for key in row))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("execution", type=Path)
    options = cli.parse_args()
    execution = options.execution
    with (ROOT / "drives.csv").open() as stream:
        schedule = list(csv.DictReader(stream))
    drives, trace = [], {}
    for expected in schedule:
        folder = execution / f"{int(expected['run']):02d}"
        result = folder / "result.json"
        run = read_json(result) if result.exists() else dict(expected, invalid_reason="no result")
        try:
            trace[run["run"]] = load_trace(folder)
        except (FileNotFoundError, ValueError) as exc:
            trace[run["run"]] = {}
            run["invalid_reason"] = run.get("invalid_reason") or f"missing or corrupt telemetry: {exc}"
        geometry = folder / "geometry.json"
        run["conflict"] = conflict(run, trace[run["run"]], read_json(geometry) if geometry.exists() else None)
        drives.append(run)
    pairs = make_pairs(drives, trace)
    exposure = exposure_review(pairs, drives)
    validate_pairs(pairs, exposure)
    collections = {
        "remembered hazard": [p for p in pairs if p["site"].startswith("R") and p["visit"] == "hazard"],
        "remembered empty": [p for p in pairs if p["site"].startswith("R") and p["visit"] == "empty"],
        "unfamiliar hazard": [p for p in pairs if p["site"].startswith("U") and p["visit"] == "hazard"],
        "unfamiliar empty": [p for p in pairs if p["site"].startswith("U") and p["visit"] == "empty"],
        "exposure": [p for p in pairs if p["visit"] == "exposure"],
    }
    hazard = collections["remembered hazard"]
    subset = [p for p in hazard if p["off_conflict"] == "possible conflict"]

    def groups(data):
        return dict(overall=aggregate(data),
                    by_road={str(road): aggregate([p for p in data if p["road"] == road])
                             for road in sorted({p["road"] for p in data})},
                    without_road_37=aggregate([p for p in data if p["road"] != 37]))

    results = {k: groups(data) for k, data in collections.items()}
    results["remembered hazard, off faced conflict"] = groups(subset)
    results["remembered hazard by clock"] = {str(tick): groups([
        p for p in hazard if int(p["trigger_tick"]) == tick]) for tick in (139, 183)}
    all_hazard, off_conflict = aggregate(hazard), aggregate(subset)
    checks = [criteria(all_hazard), criteria(off_conflict)]
    verdict = ("fail" if (all_hazard["added_collisions"] or all_hazard["added_timeouts"] or "fail" in checks)
               else "inconclusive" if "inconclusive" in checks else "pass")
    results["verdict"] = dict(overall=verdict, metrics=checks[0], possible_conflict_metrics=checks[1])
    results["exposure_checks"] = exposure
    results["counts"] = dict(outcomes=Counter(d.get("outcome") or "unavailable" for d in drives),
                             motion=Counter(p["motion"] for p in pairs),
                             parity=Counter(p["parity"] for p in pairs if "parity" in p))
    results["protected_files_match"] = (execution.joinpath("fingerprints-after.json").exists()
                                       and read_json(execution / "fingerprints-before.json")
                                       == read_json(execution / "fingerprints-after.json"))
    invalid_pairs = {n: p["invalid_reason"] for p in pairs if p["invalid_reason"]
                     for n in (p["off_run"], p["on_run"])}
    for drive in drives:
        drive["pair_invalid_reason"] = invalid_pairs.get(int(drive["run"]))
    incidents = [d for d in drives if d.get("collision") or d.get("outcome") in ("timeout", "off_route")
                 or d.get("invalid_reason") or d["pair_invalid_reason"]]
    csv_out(execution / "per-drive.csv", drives)
    csv_out(execution / "paired.csv", pairs)
    csv_out(execution / "incidents.csv", incidents)
    with (execution / "summary.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: results[k] for k in ("verdict", "counts", "protected_files_match")}, indent=2))


if __name__ == "__main__":
    main()
