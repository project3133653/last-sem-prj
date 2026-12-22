"""Audit direct-control pilot traces and aggregate matched CARLA encounter windows."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def audit(folder):
    rows = json.loads((folder / "results.json").read_text())
    sites = {}
    counts = defaultdict(int)
    with (folder / "steps.csv").open() as stream:
        ticks = csv.DictReader(stream)
        for j, row in enumerate(rows, 1):
            key = (row["seed"], row["group"])
            layout = tuple(row[k] for k in ("side", "actual_site_m", "speed_mps", "trigger_m"))
            if sites.setdefault(key, layout) != layout:
                raise ValueError(f"Unmatched site {key}")
            if row["visit"] == 1 and row["max_m"] != 0:
                raise ValueError(f"Memory carried across sequences at {j}")
            row["confirmed_hidden"] = (row["pixels_at_start"] == 0
                                       and row["van_pixels_at_start"] > 0
                                       and row["first_reveal"] is not None)
            row["condition"] = row["kind"]
            if row["kind"] == "runner":
                row["condition"] = "first" if row["visit"] == 1 else "revisit"
            changes = 0
            for n in range(1, row["steps"] + 1):
                tick = next(ticks)
                if (int(tick["journey"]) != j or int(tick["step"]) != n
                        or tick["variant"] != row["variant"]
                        or int(tick["seed"]) != row["seed"]):
                    raise ValueError(f"Trace mismatch in window {j}")
                if (tick["assisted"] != "False" or tick["override"] != "False"
                        or tick["target_kmh"] != tick["requested_kmh"]):
                    raise ValueError(f"Speed intervention in window {j}")
                changed = tick["action"] != tick["baseline_action"]
                changes += int(changed)
                if changed and not (float(tick["memory"]) or float(tick["vigilance"])):
                    raise ValueError(f"Different action without history at {j}, step {n}")
                counts["steps"] += 1
            if changes != row["changed"]:
                raise ValueError("Inconsistent number of action changes")
        if next(ticks, None) is not None:
            raise ValueError("Extra frames. Check for an incomplete run.")
    print(folder, len(rows), "windows,", counts["steps"], "direct decisions")
    with (folder / "visits.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["condition"], r["variant"]].append(r)
    stats = []
    for (case, variant), group in grouped.items():
        def middle(field, passed=False):
            values = [r[field] for r in group if r[field] is not None
                      and (not passed or r["outcome"] == "passed")]
            return round(median(values), 3) if values else None

        stats.append(dict(condition=case, variant=variant, attempts=len(group),
                          passed=sum(r["outcome"] == "passed" for r in group),
                          collisions=sum(r["outcome"] == "collision" for r in group),
                          timeouts=sum(r["outcome"] == "timeout" for r in group),
                          hidden=sum(r["confirmed_hidden"] for r in group),
                          trigger_kmh=middle("trigger_kmh"), gap_m=middle("min_gap_m"),
                          approach_kmh=middle("approach_kmh"), passage_s=middle("time_s", True)))
    return stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", nargs="+", type=Path)
    for folder in cli.parse_args().folders:
        stats = summarize(audit(folder))
        print(*stats[0])
        for row in stats:
            print(*row.values())
        (folder / "summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
