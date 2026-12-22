"""Create the numeric Member 2 handoff from frozen logs. Does not start CARLA."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from carla_env.driving import Traffic
from carla_env.history import History
from config import FPS
from v3_audit import audit_evaluation, read, require


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0., atol=1e-6, equal_nan=True)


def collect_leads(root, snapshot, out):
    samples, encounters = [], []
    inputs = pd.read_csv(snapshot / "inputs.csv")
    by_case = iter(inputs.groupby(inputs.step.eq(1).cumsum(), sort=False))
    reference = {}
    for replay, folder in ([(v, snapshot / v) for v in ("B", "A", "C", "D", "B-repeat", "B-late")]
                           + [(v, root / v / "final-test") for v in "AB"]):
        fixture = folder.parent == snapshot
        suite = "fixture" if fixture else "test"
        for case, row in zip(read(folder / "cases.json"), read(folder / "episodes.json")):
            if row["family"] != "lead":
                continue
            name, seed = row["name"], row["seed"]
            stem = f"{name}-{seed}"
            uid = f"{suite}-{replay}-{stem}"
            df = pd.read_csv(folder / (stem + ".csv"))
            require(len(df) == row["steps"] and df.step.tolist() == list(range(1, len(df)+1)), uid)
            require(not df.override.any() and not df.assisted.any(), uid)
            close(df.requested_kmh, df.target_kmh)
            valid = df.lead_id.ne(0) & df.closing_mps.gt(0)
            require(df.ttc_valid.equals(valid), uid)
            close(df.ttc_s, df.gap_m.clip(lower=0) / df.closing_mps.where(valid))
            close(df.decision_ttc_s.iloc[1:], df.ttc_s.iloc[:-1])
            close(df.danger, np.maximum.reduce([np.zeros(len(df)), 1-df.ttc_s.fillna(5)/5,
                                                1-df.gap_m.where(df.lead_id.ne(0), 12)/12]))
            close(df.vigilance, df.next_vigilance.shift(1, fill_value=0))
            expected = np.minimum(1., df.vigilance*np.exp(-1/FPS) + .8*df.danger)
            close(df.next_vigilance, expected if replay[0] in "BD" else 0.)
            close(df.decision_ttc_s.min(), np.nan if row["min_ttc_s"] is None else row["min_ttc_s"])
            trigger = row["trigger"]
            require(trigger is not None and df.trigger_tick.first_valid_index() == trigger, uid)
            trigger_m = start_gap_m = max_error = np.nan
            if fixture:
                _, x = next(by_case)
                x = x.reset_index(drop=True)
                require(x.replay.eq(replay).all() and x.variant.eq(replay[0]).all() and x.case.eq(name).all()
                        and x.seed.eq(seed).all() and x.actor_count.eq(1).all(), uid)
                close(x.step, df.step)
                close(x.input12, df.vigilance)
                close(x.input13, df.memory)
                close(x.input11.iloc[1:], df.danger.iloc[:-1])
                start_gap_m = 60*x.input1.iloc[0]
                trigger_m = x.trigger_distance_m.iloc[trigger]
                require(x.trigger_distance_m.iloc[:trigger].max() < 12 <= trigger_m, uid)
                stop = trigger+1 if case["hazard"] else len(x)
                max_error = (x.lead_speed_mps.iloc[1:stop]-case["lead_mps"]).abs().max()
                df["segment_before"] = x.segment
                df["lead_before_mps"] = x.lead_speed_mps
                df["lead_before_m"] = x.trigger_distance_m
                for i in range(14):
                    df[f"input{i}"] = x[f"input{i}"]
                current = x[[f"input{i}" for i in range(12)]].values
                if replay == "B":
                    reference[stem] = current
                elif replay != "B-late" or not case["hazard"]:
                    close(current, reference[stem])
                if not case["hazard"]:
                    close(reference[f"lead-{seed}"][:trigger+1], current[:trigger+1])
                    require(not df.collision_id.any() and row["status"] == "pass", uid)
            df["conflict_valid"] = df.pedestrian_id.ne(0)
            df["visit"] = 1
            df["run_id"] = snapshot.name if fixture else root.name
            df.insert(0, "encounter_id", uid)
            samples.append(df)
            encounters.append(dict(encounter_id=uid, suite=suite, visit=1, exposed=row["exposed"],
                                   run_id=snapshot.name if fixture else root.name, variant=replay[0], seed=seed,
                                   town="Town02", start=case["route"][0], end=case["route"][1],
                                   hazard=case["hazard"], level=("easy", "medium", "hard")[case["level"]],
                                   initial_gap_m=start_gap_m, ego_initial_mps=row["initial_speed_mps"],
                                   lead_initial_mps=row["initial_lead_mps"], lead_target_mps=case["lead_mps"],
                                   max_steady_error_mps=max_error, brake=case["brake"] if case["hazard"] else 0.,
                                   trigger_tick=trigger, trigger_distance_m=trigger_m,
                                   steps=len(df), min_gap_m=row["min_gap_m"], valid_decisions=df.decision_ttc_s.count(),
                                   min_valid_ttc_s=row["min_ttc_s"], min_post_ttc_s=df.ttc_s.min(),
                                   collision=bool(df.collision_id.any()), reds=row["reds"], status=row["status"]))
    require(next(by_case, None) is None and len(encounters) == 32, "Incomplete lead suite")
    summary = pd.DataFrame(encounters)
    require(summary.encounter_id.is_unique, "Duplicate encounter")
    summary.to_csv(out / "encounters.csv", index=False)
    pd.concat(samples, ignore_index=True).to_csv(out / "trajectory.csv", index=False)
    return summary


def collect_pilot(pilot, out):
    cases = pd.read_csv(pilot / "comparison.csv")
    require(len(cases) == 54 and cases.site.nunique() == 9, "Incomplete pilot")
    extra = []
    for row in cases.itertuples():
        t = pd.read_csv(pilot / row.site / f"{row.condition}-{row.arm}.csv")
        require(len(t) == row.steps and t.condition.eq(row.condition).all()
                and t.arm.eq(row.arm).all() and t.seed.eq(row.seed).all(), row.site)
        require(not t.override.any() and not t.assisted.any() and
                not (t.runner_conflict & t.runner_px.eq(0)).any(), row.site)
        close(t.requested_kmh, t.target_kmh)
        close(t.next_shadow_v, np.minimum(1., t.shadow_v*np.exp(-1/FPS)+.8*t.danger))
        close(t.shadow_v, t.next_shadow_v.shift(1, fill_value=0))
        close(t.runner_gap_m.min(), row.min_gap_m)
        close(t.target_cue.sum(), row.cue_ticks)
        close(t.runner_conflict.sum(), row.conflict_ticks)
        extra.append(dict(peak_branch_v=t.branch_v.max(), peak_shadow_v=t.shadow_v.max(),
                          time_to_pass_s=row.pass_step/FPS, elapsed_s=row.steps/FPS))
    for _, group in cases.groupby("site"):
        require(set(zip(group.condition, group.arm)) ==
                {(c, a) for c in ("wait", "cross") for a in ("baseline", "control", "shaped")}
                and group.seed.nunique() == 1 and group.runner_m.nunique() == 1, "Pair mismatch")
    cases = cases.join(pd.DataFrame(extra))
    cases.to_csv(out / "pilot.csv", index=False)
    return cases


def pulses(out):
    records = []
    for label, events in (("single", (0,)), ("double", (0, 6))):
        history = History("Town02", [SimpleNamespace(road_id=1, lane_id=1, s=0.)], [0.])
        for tick in range(61):
            cue = Traffic(pedestrian_id=1, pedestrian_m=10.) if tick in events else Traffic()
            history.observe(cue, 0.)
            records.append(dict(pattern=label, time_s=tick/FPS, danger=cue.danger, v=history.vigilance))
        history.reset()
        close(history.vigilance, 0.)
    data = pd.DataFrame(records)
    close(data.v.iloc[15], .48/np.e)
    close(data.v.iloc[67], .48*(1+np.exp(-.4)))
    data.to_csv(out / "pulses.csv", index=False)
    return data


INK, TEAL, BLUE, ORANGE, GRAY = "#142F45", "#007D77", "#345EB0", "#B34620", "#486277"


def page(number, title, subtitle):
    fig = plt.figure(figsize=(10, 8), facecolor="white")
    fig.text(.075, .934, "MEMBER 2     /     CARLA  0.9.15                                     RISK  &  VIGILANCE",
             color=TEAL, size=10, weight="bold")
    fig.text(.923, .934, f"{number:02d}   /   03", ha="right", size=10, color=GRAY)
    fig.text(.075, .865, title, size=22, weight="bold", color=INK)
    fig.text(.075, .825, subtitle, size=11, color=GRAY)
    fig.text(.075, .034, "Town02     /     15 Hz     /     Seed 100 for training     /     204,800 steps per policy",
             size=9, color=GRAY)
    return fig


def paragraph(fig, y, title, body):
    fig.text(.075, y, title, color=INK, weight="bold", size=13)
    fig.text(.075, y-.030, body, color=GRAY, size=11, va="top", linespacing=1.4)


def axis(fig, bottom, height, label):
    ax = fig.add_axes([.126, bottom, .79, height])
    ax.set_ylabel(label, color=GRAY, fontsize=10)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#C9D5DE")
    ax.tick_params(colors=GRAY, length=0, pad=5, labelsize=9)
    ax.grid(axis="y", color="#E2E9ED")
    ax.set_axisbelow(True)
    return ax


def report(out, root, pilot, pulse, drills, routes):
    with PdfPages(out / "Member_2.pdf") as pdf:
        fig = page(1, "B passed four more drills. Signal compliance fell.",
                   "Model A uses emotion and fear. Model B adds vigilance as an observation. Both use the same reward.")
        names = ["Lead braking", "Walking", "Running", "Lost track", "Blackout", "Retreat"]
        families = ["lead", "walk", "run", "gap", "blackout", "retreat"]
        ax = axis(fig, .54, .20, "Hazards passed")
        for v, color, dx in (("A", BLUE, -.18), ("B", TEAL, .18)):
            rows = drills[(drills.variant == v) & drills.hazard]
            y = rows.status.eq("pass").groupby(rows.family).sum().reindex(families)
            ax.bar(np.arange(6)+dx, y, width=.32, color=color, label=f"Model {v}")
        ax.set_xticks(np.arange(6), names)
        ax.set_yticks(range(4))
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.), ncol=2)
        for i, v in enumerate("AB"):
            d, r = drills[drills.variant == v], routes[routes.variant == v]
            count = lambda x: int(x.sum())
            passed = d.status.eq("pass")
            finished = r.outcome.eq("success")
            txt = (f"{v}       {count(passed)}/36 drills passed      {count(d.status.eq('collision'))} drill collisions"
                   f"       {count(finished)}/9 routes finished       {count(finished & r.red.eq(0))} clean"
                   f"       {int(r.red.sum())} red violations")
            fig.text(.075, .455-i*.042, txt, weight="bold", color=BLUE if i == 0 else TEAL, size=11)
        paragraph(fig, .346, "Held-out drills   /   Town02  34 → 39",
                  "Both passed all 18 clear controls without a sustained unnecessary stop. Neither had a lead near miss.\n"
                  "On the 28 drills both passed, A averaged 10.25 s and B averaged 10.62 s. Estimated pedestrian\n"
                  "clearance reached zero on four A passes and one B pass without a registered collision.")
        paragraph(fig, .186, "Full routes   /   Town02  28 → 83 and 70 → 11",
                  "B ran red lights on every completed route. A timed out five times. One training seed and one run\n"
                  "per condition limit the comparison. These results do not establish an overall safety improvement.")
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(2, "How long does vigilance last?",
                   "Each pulse represents a visible crossing conflict 10 m ahead. Time zero is the first update.")
        ax = axis(fig, .50, .235, "Vigilance after update")
        for label, color, style in (("double", TEAL, "-"), ("single", BLUE, "--")):
            p = pulse[pulse.pattern == label]
            ax.plot(p.time_s, p.v, color=color, lw=2.3, ls=style,
                    label="Two pulses, 0.4 s apart" if label == "double" else "One pulse")
        ax.scatter([0, .4], [.48, .48*(1+np.exp(-.4))], color=ORANGE, zorder=4, label="Danger pulse")
        ax.set(ylim=(0, 1), xlim=(-.055, 4), xlabel="Seconds since first cue")
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.), ncol=3, fontsize=9)
        paragraph(fig, .39, "A single cue leaves a short memory",
                  "A 0.60 danger pulse raises vigilance from 0 to 0.48. After one clear second it falls to 0.177.\n"
                  "A second pulse at 0.4 s raises it to 0.802. The value saturates at 1 and resets at each new journey.")
        cross, wait = pilot[pilot.condition == "cross"], pilot[pilot.condition == "wait"]
        paragraph(fig, .24, "Roadside visibility   /   Separate pilot on nine selected sites",
                  f"The three frozen pilot policies registered {int(cross.runner_collision.sum())} runner collisions in 27 crossing trials. They passed the\n"
                  f"waiting pedestrian in {int(wait.pass_step.count())} of 27 controls. A visible roadside distance alone does not activate the\n"
                  "pedestrian danger term. The pilot uses a separate response policy. Its scores are outside the A/B test.")
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(3, "A braking encounter, tick by tick",
                   "Model B   /   Held-out medium lead   /   Town02  34 → 39   /   Seed 610100   /   Dashed line at lead trigger")
        trace = root / "B" / "final-test"
        d = pd.read_csv(trace / "lead-610100.csv")
        clear = pd.read_csv(trace / "lead-clear-610100.csv")
        plots = [
            ("Risk (0–1)", [(d, "danger", "Danger", ORANGE), (d, "next_vigilance", "Vigilance", TEAL)]),
            ("Speed (m/s)", [(d, "speed_mps", "Braking lead", TEAL), (clear, "speed_mps", "Clear control", BLUE)]),
            ("Target (km/h)", [(d, "requested_kmh", "Requested", BLUE), (d, "target_kmh", "Applied target", ORANGE)]),
            ("Actuation", [(d, "throttle", "Throttle", TEAL), (d, "brake", "Brake", ORANGE)])]
        for i, (name, lines) in enumerate(plots):
            ax = axis(fig, .67-.16*i, .103, name)
            for data, col, key, color in lines:
                ax.step(data.elapsed_s, data[col], where="post", label=key, color=color,
                        lw=1.65 if col != "requested_kmh" else 3.2, ls="--" if col == "target_kmh" else "-")
            ax.axvline(d.trigger_tick.max()/FPS, color=GRAY, ls="--", lw=1)
            ax.set_xlim(0, max(d.elapsed_s.max(), clear.elapsed_s.max()))
            ax.set_yticks([[0, .5, 1], [0, 3, 6], [0, 12, 25], [0, .5, 1]][i])
            ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower right", bbox_to_anchor=(1, .96))
            if i < 3:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Simulation time (s)")
        fig.text(.075, .084, f"Minimum valid TTC {d.decision_ttc_s.min():.3f} s   /   Minimum gap {d.gap_m.min():.2f} m"
                 "   /   All requested targets matched. No override was active.", color=INK, size=10)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("pilot", type=Path)
    cli.add_argument("--run", type=Path, default=Path("runs/v3-match-20261220-104142-240872"))
    cli.add_argument("--regression", default="regression-20261220-112857-615893")
    cli.add_argument("--out", type=Path, default=Path("../member2"))
    args = cli.parse_args()
    root, out = args.run, args.out
    out.mkdir(parents=True, exist_ok=True)
    drills = pd.DataFrame([row for v in "AB" for row in audit_evaluation(root/v/"final-test", v)])
    require(len(drills) == 72 and read(root/"A/final-test/cases.json") == read(root/"B/final-test/cases.json"),
            "A/B test mismatch")
    routes = pd.DataFrame(read(root / args.regression / "results.json"))
    require(len(routes) == 18, "Wrong full-route schedule")
    for df in drills, routes:
        df["duration_s"] = df.steps / FPS
    drills.to_csv(out / "drills.csv", index=False)
    routes.to_csv(out / "routes.csv", index=False)
    summary = collect_leads(root, args.snapshot, out)
    print(summary.iloc[:6].to_string(index=False))
    pilot = collect_pilot(args.pilot, out)
    print(pilot.groupby(["condition", "arm"]).agg({"runner_collision": "sum", "pass_step": "count",
          "min_gap_m":"min", "near_wait_s":"sum", "reds":"sum", "cue_break":"sum", "conflict_ticks":"sum"}))
    pulse = pulses(out)
    report(out, root, pilot, pulse, drills, routes)
    print(out / "Member_2.pdf")


if __name__ == "__main__":
    main()

