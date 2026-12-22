"""Verify training parity, score consistency and checkpoint provenance from CSV logs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v3_score import summarize, rank, write_json


def read(path):
    return json.loads(path.read_text())


def require(condition, why):
    if not condition:
        raise ValueError(why)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_trace(path, variant, *, camera_loss=None, dynamic_speed=False):
    df = pd.read_csv(path, low_memory=False)
    require(set(df.variant) == {variant} and (df.memory == 0).all(), f"Wrong inputs in {path}")
    require(not df.assisted.any() and not df.override.any(), f"Unexpected assistance in {path}")
    if dynamic_speed:
        require((df.target_kmh >= 0).all() and (df.target_kmh <= df.requested_kmh).all(),
                f"Unsafe speed cap in {path}")
        limited = df.target_kmh.lt(df.requested_kmh)
        require(df.speed_limited.eq(limited).all(), f"Unlogged speed limit in {path}")
    else:
        require(np.allclose(df.target_kmh, df.requested_kmh), f"Request changed in {path}")
    require(np.allclose(df.base_reward + .1*df.emotional_reward - .05*df.fear_penalty,
                        df.reward, atol=1e-6, rtol=0), f"Reward mismatch in {path}")
    expected = np.minimum(1, df.vigilance * np.exp(-1/15) + .8*df.danger) if variant == "B" else 0.
    require(np.allclose(df.next_vigilance, expected, atol=1e-6), f"History update failed in {path}")
    require(np.allclose(df.next_vigilance.shift(1).where(df.step != 1, 0.),df.vigilance),
            f"History reset failed in {path}")
    require((df.loc[df.track_missing, "decision_pedestrian_id"] == 0).all(), f"Hidden actor in {path}")
    blackout = df.case.eq("blackout") if camera_loss is None else camera_loss
    require((df.camera_lost == (df.track_missing & blackout)).all(),
            f"Incorrect blackout mode in {path}")
    return df


def audit_evaluation(folder, variant, *, dynamic_speed=False):
    cases, rows = read(folder / "cases.json"), read(folder / "episodes.json")
    require(len(cases) == len(rows), "Incomplete suite")
    for c,r in zip(cases, rows):
        require(c["seed"]==r["seed"] and r["variant"]==variant and c["hazard"]==r["hazard"]
                and c["family"]==r["family"], "Wrong evaluation schedule")
        df = audit_trace(folder / f"{r['name']}-{r['seed']}.csv", variant,
                         camera_loss=c.get("camera_loss"), dynamic_speed=dynamic_speed)
        require(len(df)==r["steps"] and df.iloc[-1].outcome==r["outcome"]
                and df.crossed_red.sum()==r["reds"] and df.track_missing.sum()==r["masked"]
                and (df.seed==r["seed"]).all(), "Evaluation trace disagrees with episode")
        require(not (r["status"]=="pass" and (not r["exposed"] or r["reds"] or
                    r["outcome"] not in ["success","passed_site"])), "Invalid pass")
        if r["status"]=="collision":
            require(bool(df.collision_id.iloc[-1]),"Missing collision ID")
    require(read(folder/"metrics.json")==dict(**summarize(rows),rank=rank(rows)), "Wrong summary")
    return rows


def audit_variant(folder, partial=False):
    variant = folder.name
    cfg = read(folder / "plan.json")
    total, board = 0, []
    for stage in cfg["stages"]:
        stage_folder = folder / stage["name"]
        if partial and not (stage_folder/"validation/metrics.json").exists():
            break
        d = audit_trace(stage_folder / "steps.csv",variant)
        require(len(d)==stage["steps"], "Training step mismatch")
        total += len(d)
        for i, c in enumerate(stage["schedule"]):
            block = d.iloc[i*512:(i+1)*512]
            name = c["family"] if c["hazard"] or c["full"] else c["family"]+"-clear"
            require(len(block)==512 and (block.block==i).all() and (block.case==name).all()
                    and (block.seed==c["seed"]).all() and (block.route_start==c["route"][0]).all()
                    and (block.route_end==c["route"][1]).all(), f"Incorrect block {i}")
        rows = audit_evaluation(stage_folder / "validation", variant)
        require(read(stage_folder/"validation/cases.json")==cfg["validation"], "Validation changed")
        board.append(dict(name=stage["name"],steps=total,rank=rank(rows)))
        print(variant, stage["name"], total, "training collisions", int(d.outcome.eq("collision").sum()),
              "V active", int((d.vigilance>.01).sum()), "validation", summarize(rows), flush=True)
    if not partial:
        best = max(board, key=lambda r:r["rank"])
        require(total==cfg["total_steps"]==204800, "Wrong budget")
        require(read(folder/"selection.json")==dict(best=best,stages=board), "Selection mismatch")
        require(fingerprint(folder/"best.zip")==fingerprint(folder/best["name"]/"model.zip"),
                "Best checkpoint mismatch")
        require(fingerprint(folder/"model.zip")==fingerprint(folder/"mixed/model.zip"),
                "Final checkpoint mismatch")
    return board


def compare(root):
    cfg = read(root/"schedule.json")
    output = {}
    for variant in ("B","A"):
        folder = root / variant
        require(read(folder/"plan.json")==dict(cfg,variant=variant,vigilance=variant=="B",location_memory=False),
                "Policies trained with different settings")
        audit_variant(folder)
    require(read(root/"A/initial.json")==read(root/"B/initial.json"),"Different initial weights")
    for tag in ("final","best"):
        for split in ("test","familiar"):
            key = tag+"-"+split
            output[key] = {}
            schedules = []
            for variant in ("B","A"):
                folder = root / variant
                selected = read(folder/"selection.json")["best"]
                target = folder / key
                if tag=="best" and selected["steps"] == 204800:
                    target = folder / ("final-"+split)
                cases = read(target/"cases.json")
                schedules.append(cases)
                if split=="test":
                    require(cfg["test"]==cases, "Test schedule changed")
                rows = audit_evaluation(target,variant)
                output[key][variant] = summarize(rows)
                print(key,variant,output[key][variant])
                output[key][variant]["checkpoint_steps"] = 204800 if tag=="final" else selected["steps"]
                for family in sorted(set(r["family"] for r in rows)):
                    scores = summarize([r for r in rows if r["family"]==family])
                    output[key][variant].setdefault("by_family",{})[family] = scores
                output[key][variant]["episodes"] = rows
            require(schedules[0]==schedules[1], "Unpaired evaluation")
    write_json(root/"comparison.json",output)
    with (root/"comparison.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["comparison","case","seed","level","hazard","B_result","A_result",
                         "B_steps","A_steps","B_masked","A_masked","B_gap_m","A_gap_m"])
        for key,data in output.items():
            for b,a in zip(data["B"]["episodes"],data["A"]["episodes"]):
                writer.writerow([key,b["name"],b["seed"],b["level"],b["hazard"],b["status"],a["status"],
                                 b["steps"],a["steps"],b["masked"],a["masked"],b["min_gap_m"],a["min_gap_m"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--partial",choices=["A","B"])
    args=p.parse_args()
    if args.partial:
        audit_variant(args.root/args.partial,True)
    else:
        compare(args.root)
