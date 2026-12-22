"""Reproducible paired drill schedules. Distances are route metres."""
from dataclasses import dataclass, replace
import random

TRAIN, VALID, TEST, SIGNAL = (28, 83), (21, 26), (34, 39), (70, 11)
FAMILIES = ("lead", "walk", "run", "gap", "blackout", "retreat")
BLOCK = 512
# A pair always receives two full blocks, even if one driver crashes earlier.
STAGES = (
    ("signals", 40, ("signal",)),
    ("braking", 80, ("lead",)),
    ("crossings", 80, ("walk", "run")),
    ("loss", 80, ("gap", "blackout", "retreat", "truck")),
    ("mixed", 120, FAMILIES + ("truck", "signal")),
)


@dataclass(frozen=True)
class Case:
    family: str
    seed: int
    route: tuple
    hazard: bool
    level: int
    ego_mps: float = 0.
    lead_index: int = 14
    lead_mps: float = 5.
    brake: float = 1.
    site_m: float = 53.
    side: str = "right"
    trigger_m: float = 5.8
    speed_mps: float = 4.1
    gap_ticks: int = 0
    camera_loss: bool = False
    full: bool = False

    @property
    def name(self):
        return self.family if self.hazard or self.full else self.family + "-clear"

    @property
    def kind(self):
        return self.family

    @property
    def mode(self):
        if self.full:
            return "clear"
        if self.family == "lead":
            return self.name
        if self.family == "truck":
            return "occluded"
        return "dash" if self.hazard else "dash-clear"

    @property
    def limit(self):
        return 2600 if self.full else 390


def pair(family, seed, route, level):
    rng = random.Random(seed)
    if family == "signal":
        return [Case(family, seed, SIGNAL, False, level, full=True)]
    base = Case(family, seed, route, True, level,
                ego_mps=(0., 2., 4.)[level], lead_index=(17, 14, 12)[level],
                lead_mps=(6.8, 6.5, 6.2)[level], brake=(.65, .85, 1.)[level])
    if family == "truck":
        base = replace(base, route=TRAIN, ego_mps=0., trigger_m=(29., 27., 25.)[level],
                       speed_mps=3.2, site_m=73.)
    elif family != "lead":
        walk = family == "walk"
        loss = family in ("gap", "blackout")
        base = replace(base, site_m=rng.uniform(40., 60.), side=rng.choice(("right", "left")),
                       trigger_m=(19., 16., 13.)[level] if walk else (10., 7.8, 5.8)[level],
                       speed_mps=(1.3, 1.5, 1.7)[level] if walk else (4., 4.6, 4.1)[level],
                       gap_ticks=(8, 12, 15)[level] if loss else 0, camera_loss=family == "blackout")
    return [base, replace(base, hazard=False)]


def schedule(seed, index):
    _, blocks, families = STAGES[index]
    rng = random.Random(seed + index * 10000)
    out = []
    # A signal block has no hazard partner. Reserve eight mixed blocks for refresh.
    if index == 0:
        return [pair("signal", seed + i, SIGNAL, 1)[0] for i in range(blocks)]
    if "signal" in families:
        families = families[:-1]
        out.extend(pair("signal", seed + index * 10000 + i, SIGNAL, 1)[0] for i in range(8))
    for i in range((blocks - len(out)) // 2):
        family = families[i % len(families)]
        level = (i // len(families)) % 3
        out.extend(pair(family, seed + index * 10000 + 100 + i, TRAIN, level))
    rng.shuffle(out)
    assert len(out) == blocks
    return out


def suite(split):
    if split not in ("validation", "test"):
        raise ValueError(split)
    validation = split == "validation"
    route = VALID if validation else TEST
    offset = 510000 if validation else 610000
    levels = (1,) if validation else (0, 1, 2)
    return [c for level in levels for i, family in enumerate(FAMILIES)
            for c in pair(family, offset + level * 100 + i, route, level)]


def familiar():
    return [Case("route", 71001, TRAIN, False, 1, full=True),
            Case("signal", 71005, SIGNAL, False, 1, full=True),
            *pair("truck", 71004, TRAIN, 1)]
