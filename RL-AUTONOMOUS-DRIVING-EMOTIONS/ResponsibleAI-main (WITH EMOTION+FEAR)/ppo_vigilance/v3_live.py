"""Interactive CARLA spectator. All camera frames stay in memory."""
from pathlib import Path
import time

import pygame
import torch

from config import TARGETS_KMH

from ppo_baseline import load_policy
from v3_cases import familiar, suite
from v3_env import open_drills

DARK = (12, 22, 34)
PANEL = (21, 36, 52)
INK = (239, 245, 251)
MUTED = (160, 185, 202)
TEAL = (83, 222, 193)
AMBER = (255, 195, 91)
RED = (255, 117, 116)
TITLES = {"lead": "Emergency braking", "walk": "Walking pedestrian", "run": "Sudden runner",
          "gap": "Pedestrian tracking loss", "blackout": "Camera and track loss",
          "retreat": "Pedestrian retreat", "truck": "Parked truck", "route": "Clear route",
          "signal": "Traffic signals", "pause": "Pedestrian pauses in lane",
          "follow": "Following pedestrian"}
RECOVERY_LABELS = {"clear": "Clear", "conflict": "Crossing active",
                   "track_lost": "Waiting for track", "checking_clearance": "Confirming clearance"}


def scenes():
    cases = suite("test")
    road, signal, truck, truck_clear = familiar()
    # Put the physical occlusion first, followed by the held-out medium cases.
    return [truck, truck_clear] + cases[12:24] + [signal, road] + cases[:12] + cases[24:]


class Viewer:
    def __init__(self, car, models, *, version=3, model_labels=None, tour_indices=None):
        self.variants = tuple(models) or ("A", "B")
        self.compare = len(self.variants) > 1
        self.version = f"V{version}" if isinstance(version, int) else version
        self.model_labels = model_labels or {"A": "A   Baseline", "B": "B   + Vigilance"}
        self.tour_indices = tour_indices
        pygame.font.init()
        self.screen = pygame.display.set_mode((1140, 584))
        title = "policy comparison" if self.compare else "vigilance replay"
        self.town = getattr(getattr(car, "args", None), "town", "Town02")
        pygame.display.set_caption(f"CARLA / {self.town} / {self.version} {title}")
        self.fonts = {n: pygame.font.SysFont("dejavusans", n, bold=(n >= 20))
                      for n in (13, 14, 16, 20, 24, 30)}
        self.car, self.models = car, models
        self.cases = scenes()
        if not self.compare:
            # Start on the signal route, then offer the medium paired drills.
            self.cases = self.cases[14:16] + self.cases[2:14] + self.cases[:2] + self.cases[16:]
        self.index = 0
        self.variant = "B" if "B" in self.variants else self.variants[0]
        self.clock = pygame.time.Clock()
        self.tour = None
        self.advance_at = None
        self.paused = True
        self.last_input = time.monotonic()
        self.half_speed = False
        self.steps_shown = 0
        self.reds = 0

    def text(self, value, x, y, size=16, color=INK):
        self.screen.blit(self.fonts[size].render(str(value), True, color), (x, y))

    def draw(self, info=None, result=None):
        car, c = self.car, self.cases[self.index]
        image = pygame.surfarray.make_surface(car.image.swapaxes(0, 1))
        self.screen.fill(DARK)
        self.screen.blit(pygame.transform.smoothscale(image, (880, 440)), (0, 60))
        pygame.draw.rect(self.screen, PANEL, (880, 60, 260, 440))
        title = TITLES[c.family]
        if c.camera_loss and c.gap_ticks >= c.limit:
            title = "Persistent camera blackout"
        self.text(f"{self.index+1:02d}/{len(self.cases)}   {title}", 16, 14, 20)
        label = ("Hazard" if c.hazard else "Clear") if not c.full else "Route"
        level = ("Easy", "Medium", "Hard")[c.level]
        route_label = getattr(car, "route_label", f"{self.town}   {c.route[0]} → {c.route[1]}")
        self.text(f"{route_label}     {label}   {level if not c.full else ''}", 497, 19, 14, MUTED)
        self.text(self.model_labels[self.variant], 900, 14, 20, TEAL)
        self.text("Speed", 900, 81, 14, MUTED)
        self.text(f"{car.speed_mps*3.6:4.1f} km/h", 899, 101, 30)
        action_labels = ("STOP", "SLOW", "GO")
        requested = info.get("policy_action", info["action"]) if info else None
        action = action_labels[requested] if requested is not None else "READY"
        speed_target = f"   {TARGETS_KMH[requested]} km/h" if requested is not None else ""
        self.text("PPO target", 900, 155, 14, MUTED)
        self.text(action + speed_target, 900, 177, 20,
                  RED if action=="STOP" else AMBER if action=="SLOW" else INK)
        if info and "dynamic_speed" in info:
            target = f"Applied target   {info['target_kmh']:.1f} km/h"
            self.text(target, 900, 204, 13, AMBER if info["speed_limited"] else MUTED)
        elif info and info.get("recovery_override"):
            applied = action_labels[info["recovery_action"]]
            self.text(f"Recovery applied {applied}", 900, 204, 13, AMBER)
        elif info and info.get("anticipation_enabled") and requested < info["frozen_response_action"]:
            self.text("Anticipation lowered target", 900, 204, 13, AMBER)
        v, lost, blind = getattr(car, "vigilance_hud", (0., False, False)) if info else (0., False, False)
        retained = info.get("post_clear_vigilance", 0.) if info else 0.
        vigilance = ("Retained vigilance", retained, TEAL) if retained else ("Policy vigilance", v, TEAL)
        for i, (key, value, color) in enumerate([
                vigilance, ("Brake command", info["command_brake"] if info else 0., RED)]):
            y = 225 + i*57
            self.text(key, 900, y, 14, MUTED)
            percent = "<1%" if key == "Retained vigilance" and value < .01 else f"{value:.0%}"
            self.text(percent, 1070, y, 14)
            pygame.draw.rect(self.screen, (54, 72, 92), (900, y+25, 216, 7))
            pygame.draw.rect(self.screen, color, (900, y+25, round(216*value), 7))
        self.text("Decision input", 900, 347, 14, MUTED)
        self.text(("Camera + track lost" if blind else "Track lost") if lost else "Live", 900, 369, 16,
                  AMBER if lost else TEAL)
        if info and "background_vehicles" in info:
            gap_m = info["rear_gap_m"]
            rear = f"{gap_m:.1f} m" if gap_m is not None else "—"
            self.text(f"Traffic {info['background_vehicles']}    Rear gap {rear}", 900, 394, 13, MUTED)
        elif info and "dynamic_speed" in info:
            labels = {"dynamic_lead": "Lead vehicle", "dynamic_crossing": "Pedestrian",
                      "dynamic_recovery": "Unresolved crossing",
                      "dynamic_post_clear": "Post-crossing ramp"}
            if info["dynamic_speed"]:
                cap = labels.get(info["control_reason"], "Ready")
                self.text(f"Speed cap   {cap}", 900, 394, 13, MUTED)
            else:
                self.text("Speed cap   Off", 900, 394, 13, MUTED)
        elif info and "anticipation_enabled" in info:
            if not info["anticipation_enabled"]:
                cue = "Off"
            elif info["secondary_cue"] > .1:
                cue = "Second pedestrian"
            elif info["lead_braking_cue"] > .1:
                cue = "Lead slowing"
            elif max(info["lead_closing_cue"], info["lead_urgent_cue"]) > .1:
                cue = "Closing on lead"
            elif info["inward_pedestrian_cue"] > .1:
                cue = "Pedestrian approaching"
            else:
                cue = "Monitoring"
            self.text(f"Anticipation   {cue}", 900, 394, 13, MUTED)
        self.text(f"Distance   {car.progress_m:.1f} m", 900, 415, 16)
        duration_s = getattr(car, "ride_duration_s", None)
        if duration_s is None:
            elapsed = f"{car.steps / 15:.1f} s"
        else:
            mins, secs = divmod(car.steps // 15, 60)
            total_mins, total_secs = divmod(duration_s, 60)
            elapsed = f"{mins:02d}:{secs:02d} / {total_mins:02d}:{total_secs:02d}"
        self.text(f"Elapsed   {elapsed}", 900, 442, 16)
        if info and "recovery_phase" in info:
            state = RECOVERY_LABELS[info["recovery_phase"]] if info["recovery_enabled"] else "Off"
            if state == "Clear" and retained:
                state = "Post-crossing check"
            self.text(f"Recovery   {state}", 900, 471, 14, TEAL if state == "Clear" else MUTED)
        elif not self.compare:
            state = ("Red", "Yellow", "Green")[info["light_state"]] if info and info.get("light_id") else "—"
            self.text(f"Signal   {state}   |   Violations   {self.reds}", 900, 471, 14)
        if result:
            status = result.get("display_status", result["status"]).replace("_"," ").upper()
            if (info and info.get("recovery_enabled") and result["outcome"] == "timeout"
                    and result.get("pending_at_end") and car.speed_mps < .2):
                status = "STOPPED · CLEARANCE UNCONFIRMED"
            hint = "Space to replay"
            if self.tour:
                hint = "Next replay in 3 s"
            elif self.compare:
                hint = "Space to switch policy and drive the same case"
            gap_m = result.get("min_gap_m")
            clearance = f"    Min gap {gap_m:.2f} m" if gap_m is not None else ""
            ttc = result.get("min_ttc_s")
            if ttc is not None:
                clearance += f"    Min TTC {ttc:.2f} s"
            self.text(f"{status}{clearance}    {hint}", 16, 510, 16,
                      TEAL if status == "PASS" else AMBER)
        else:
            self.text("Paused    Space to drive" if self.paused else "Driving    Space to pause",
                      16, 510, 16, AMBER if self.paused else TEAL)
        self.text("0.5x" if self.half_speed else "1x", 820, 510, 16, MUTED)
        tour = "A/B tour" if self.compare else "Tour"
        policy = "A / B   Policy     " if self.compare else ""
        self.text(f"T   {tour}     ← / →   Case     {policy}R   Replay     S   Speed     Esc   Exit",
                  16, 548, 14, MUTED)
        self.text(f"{self.version}   •   Live", 975, 548, 14, TEAL)
        pygame.display.flip()
        if self.steps_shown == 0:
            print("Live viewport ready", pygame.display.get_driver(), self.screen.get_size(), flush=True)
        self.steps_shown += 1

    def handle(self, result):
        if time.monotonic() - self.last_input > 1800:
            return "quit"
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type != pygame.KEYDOWN:
                continue
            self.last_input = time.monotonic()
            k = event.key
            if k == pygame.K_ESCAPE:
                return "quit"
            if k == pygame.K_t:
                return self.start_tour()
            if k not in (pygame.K_s, pygame.K_SPACE) or (k == pygame.K_SPACE and result):
                self.tour = None
            switch_keys = (pygame.K_a, pygame.K_b) if self.compare else ()
            if k in (pygame.K_RIGHT, pygame.K_LEFT, pygame.K_r, *switch_keys) or (
                    k == pygame.K_SPACE and result):
                if k in (pygame.K_RIGHT, pygame.K_LEFT):
                    self.index = (self.index + (1 if k == pygame.K_RIGHT else -1)) % len(self.cases)
                elif k in (pygame.K_a, pygame.K_b):
                    self.variant = "A" if k == pygame.K_a else "B"
                elif k == pygame.K_SPACE and self.compare:
                    self.variant = "A" if self.variant == "B" else "B"
                self.paused = False
                return "reset"
            if k == pygame.K_SPACE:
                self.paused = not self.paused
            if k == pygame.K_s:
                self.half_speed = not self.half_speed
        if result and self.tour and time.monotonic() >= self.advance_at:
            return self.next_case()
        return "hold" if self.paused or result else "drive"

    def start_tour(self):
        default = (2, 4, 6, 8, 10, 12, 0, 14) if self.compare else (0, 2, 4, 6, 8, 10, 14)
        indices = default if self.tour_indices is None else self.tour_indices
        self.tour = [(idx, variant) for idx in indices for variant in self.variants]
        return self.next_case()

    def next_case(self):
        self.index, self.variant = self.tour.pop(0)
        self.advance_at = None
        self.paused = False
        return "reset"

    def run(self, env):
        # Draw after scoring so the viewer and the evaluation show identical outcomes.
        self.car._display = lambda info: None
        while True:
            c = self.cases[self.index]
            env.configure(self.variant)
            env.fixed = c
            obs, _ = env.reset(seed=c.seed)
            info = result = None
            self.reds = 0
            self.draw()
            print("Scene", c.name, c.seed, self.variant, flush=True)
            while True:
                self.clock.tick(8 if self.half_speed else 15)
                mode = self.handle(result)
                if mode == "quit":
                    return
                if mode == "reset":
                    break
                if mode == "drive":
                    action = int(self.models[self.variant].predict(obs, deterministic=True)[0])
                    obs, _, done, truncated, info = env.step(action)
                    self.reds += int(info["crossed_red"])
                    if done or truncated:
                        result = env.result(info)
                        self.advance_at = time.monotonic() + 3
                        print("Live outcome", result, flush=True)
                self.draw(info, result)


def show(run, folder, port):
    if not run:
        raise ValueError("Supply --run pointing to the V3 training folder")
    models = {}
    for variant in "AB":
        model = load_policy(Path(run)/variant/"model.zip", resume=True)
        if (model.training_profile != "v3" or model.observation_variant != variant
                or model.num_timesteps != 204800):
            raise ValueError("Expected the two final V3 checkpoints")
        model.policy.set_training_mode(False)
        models[variant] = model
    torch.set_num_threads(2)
    with open_drills(folder, port, live=True) as env:
        Viewer(env.unwrapped, models).run(env)
