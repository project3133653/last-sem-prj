"""Member 2 integration fixture for the shared V3 observation contract."""
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
import csv

import carla
import numpy as np
import torch

import v3_env
from run import OUTPUT
from v3_cases import VALID, pair
from v3_score import evaluate, write_json


class SteadyLead(v3_env.Braking):
    """Keep only the scripted lead at fixed speed until its braking trigger."""
    def start(self):
        super().start()
        self.started = self.released = False

    def advance(self):
        if self.lead is None:
            return
        if not self.started:
            self.lead.enable_constant_velocity(carla.Vector3D(x=self.env.drill.lead_mps))
            self.started = True
        distance = self.lead.get_location().distance(self.lead_start)
        if self.env.drill.hazard and distance >= 12. and not self.released:
            self.lead.disable_constant_velocity()
            self.released = True
        super().advance()


def main():
    folder = OUTPUT / datetime.now().strftime("m2-snapshot-%Y%m%d-%H%M%S-%f")
    folder.mkdir()
    print(folder)
    torch.set_num_threads(2)
    snapshots = []
    late_until = 0

    def observe(env, obs):
        nonlocal late_until
        car = env.unwrapped
        traffic = car.traffic
        if set(obs) != {"camera", "vehicle", "waypoints", "traffic"}:
            raise ValueError("Unexpected policy key")
        values = np.clip(traffic.features(), -1., 1.)
        np.testing.assert_allclose(obs["traffic"][:12], values[:12], atol=1.e-6)
        expected = env.history.features(env.variant, car.progress_m)
        np.testing.assert_allclose(obs["traffic"][12:], expected, atol=1.e-6)
        if car.steps == 0 and obs["traffic"][12]:
            raise ValueError("Vigilance not reset")
        lead = car.scenario.lead
        if car.steps == 0:
            late_until = 0
        # A separate scripted late response exercises one near-miss outcome.
        # Only the ordered observations and decision index affect its actions.
        if variant == "B-late" and not late_until and obs["traffic"][3] and obs["traffic"][4] < .135:
            late_until = car.steps + 48
        wp = car.route[car.index]
        snapshots.append(dict(replay=variant, segment=f"Town02/{wp.road_id}/{wp.lane_id}/{int(wp.s // 10)}",
                              variant=env.variant, case=env.case.name, seed=env.case.seed,
                              step=car.steps+1, actor_count=len(car.scenario.actors),
                              lead_speed_mps=lead.get_velocity().length() if lead else None,
                              trigger_distance_m=lead.get_location().distance(car.scenario.lead_start)
                              if lead else None, **{f"input{i}": float(x) for i, x in enumerate(obs["traffic"])}))
        return 0 if car.steps < late_until else 2

    cases = [c for level in range(3) for c in pair("lead", 420000+level, VALID, level)]
    with v3_env.open_drills(folder, 2130) as env, patch.object(v3_env, "Braking", SteadyLead):
        env.verify_cleanup = True
        for variant in ("B", "A", "C", "D", "B-repeat", "B-late"):
            env.configure(variant[0])
            evaluate(None, env, cases if variant in ("B", "B-repeat") else cases[2:4], folder/variant, observe)
    with (folder/"inputs.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(snapshots[0]))
        w.writeheader()
        w.writerows(snapshots)
    write_json(folder/"protocol.json", dict(route=VALID, ego_action="GO except B-late stops for 48 ticks upon first TTC below 1.35 s", overrides=False,
               lead_speed="CARLA constant velocity until trigger, maintained on clear",
               trigger_distance_m=12, all_inputs_checked=len(snapshots), recording=False))


if __name__ == "__main__":
    main()
