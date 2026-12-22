"""Replay paired crossings with the original PPO+BC controller and active traffic."""
import argparse
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import get_context

from config import ROOT
from eval import evaluate, evaluation_args


@dataclass(frozen=True)
class Site:
    town: str
    start: int
    end: int
    runner_m: float | None
    seed: int = 72007


# Each name identifies the town and the start spawn index. The original
# Town02 drive uses three seeded vans. Shorter drives use one fixed van.
SITES = {
    "town01-105": Site("Town01", 105, 164, 78.7),
    "town01-116": Site("Town01", 116, 94, 84.4),
    "town01-239": Site("Town01", 239, 245, 78.6),
    "town02-28": Site("Town02", 28, 83, None),
    "town02-37": Site("Town02", 37, 24, 76.2),
    "town02-11": Site("Town02", 11, 34, 74.3),
    "town03-67": Site("Town03", 67, 15, 81.4),
    "town03-92": Site("Town03", 92, 208, 79.4),
    "town03-93": Site("Town03", 93, 235, 70.8),
}


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=[*SITES, "all"], default="town02-28",
                        help="Town and start spawn index, or all sites in sequence")
    parser.add_argument("--gui", action="store_true", help="Show the live chase and dashboard views")
    parser.add_argument("--video", action="store_true", help="Save replay.avi in the run directory")
    parser.add_argument("--wait", action="store_true", help="Keep the final pedestrian at the curb")
    parser.add_argument("--port", type=int, default=2010)
    return parser.parse_args(argv)


def build_run(options, name):
    site = SITES[name]
    args, model = evaluation_args([
        "--scenario", "occluded", "--town", site.town, "--route", str(site.start), str(site.end),
        "--seed", str(site.seed), "--with_traffic", "--vehicles", "25",
        "--crossings", "3" if site.runner_m is None else "1",
        "--original_braking", "--port", str(options.port),
    ])
    args.gui = options.gui
    args.video = options.video
    args.blind_pair = "wait" if options.wait else "cross"
    args.pair_site = name
    args.pair_position_m = site.runner_m
    return args, model


def run_site(options, name, root):
    args, model = build_run(options, name)
    args.output_dir = root / name
    print(f"Site {name} | {args.blind_pair}", flush=True)
    evaluate(args, model)


def main(argv=None):
    options = parse_options(argv)
    root = ROOT / "runs" / datetime.now().strftime("paired-crossings-%Y%m%d-%H%M%S-%f")
    if options.site != "all":
        run_site(options, options.site, root)
        return
    # Traffic Manager retains its port for the lifetime of the Python client.
    # Finish each client before the next private server reuses those ports.
    context = get_context("spawn")
    for name in SITES:
        process = context.Process(target=run_site, args=(options, name, root))
        process.start()
        process.join()
        if process.exitcode:
            raise SystemExit(f"Evaluation stopped at {name} (exit {process.exitcode}). See {root}")


if __name__ == "__main__":
    main()
