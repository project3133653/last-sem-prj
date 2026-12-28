# Member 3 — Pedestrian Crossings, Repeated Routes, and Memory

| Assignment | Value |
| --- | --- |
| Member ID | `member-3` |
| Team member name | Add your name here |
| Training run | C · Emotion + fear + location memory |
| Suggested branch | `member-3/crossing-memory` |
| Current task | Select the first applicable unchecked item when you begin |

## Start a session

**Required environment** — Use only `carla-ppo` for all project work, including package installs, simulation, tests, training and evaluation. Never use `base` or another environment. In every new shell, run `conda activate carla-ppo` and verify `test "$CONDA_DEFAULT_ENV" = carla-ppo`. Stop if activation or verification fails. Use the same interpreter for IDEs and notebooks.

Use this guide when the user identifies themselves as Member 3 or explicitly points the agent to this file as their assignment. If the assignment is ambiguous, confirm the member number with the user. Identify the member and task ID at the start of the session. The suggested branch is a cue and can be adapted to the team’s Git workflow.

Read the contributor guide and shared plan. Work in `RL-AUTONOMOUS-DRIVING-EMOTIONS/ResponsibleAI-main (WITH EMOTION+FEAR)`. [Contributor guide](AGENTS.md) · [Shared task division and interfaces](TEAM_TASK_DIVISION.md)

All four variants use the existing emotional reward and fear penalty with the same weights. Train from a fresh initialization with the shared seeds and budget. Only the vigilance (V) and location memory (M) observation slots vary across models.

Before starting a task, read the other three member guides. Check each member’s current task, recent progress, and handoff notes for related work, shared interface changes, and blockers. Coordinate any overlap with the member who owns that work. [Member 1](MEMBER_1.md) · [Member 2](MEMBER_2.md) · [Member 4](MEMBER_4.md)

## Own this work

Own the occluded pedestrian scenario, route segment indexing, and persistent spatial risk. Proposed module locations are `scenarios/pedestrian_crossing.py`, `route_segments.py`, and `memory.py`.

Build a synthetic route with two lanes, a repeated hazard segment, and a matched safe site. Use supplied danger values to test memory before CARLA or Member 2’s risk module is available.

## Weeks 1–2 · M3-04

Start with a scripted ego vehicle and a parked van at a fixed Town02 crossing. Vary pedestrian release time and walking speed. Replay the same approach with the crossing clear. Reset and clean up the pedestrian and occluder between runs. Test a sequence of two crossings, two clear visits and a reappearance.

Before full training, share the replay evidence for your part of the [scenario readiness checks](TEAM_TASK_DIVISION.md#scenario-readiness).

## Task checklist

- [ ] **M3-04** (W1–2) — Script the occluded crossing and matched absent visits. Expose a predicted crossing conflict only after visibility. Record hazard presence and exposure for the evaluator.
- [ ] **M3-01** (W1–2) — Key each 10 m road segment by map, road, lane, and longitudinal segment. Retrieve the highest stored risk along the next 20–30 m of the planned route. Test that adjacent lanes remain independent.
- [ ] **M3-02** (W2–3) — Store caution, visits, severity, and event time. Update once per encounter with `M_next = M + eta * D * (1 - M)`. Apply `M_next = beta * M` once on a confirmed clear passage. Retain caution when successful avoidance leaves the hazard uncertain.
- [ ] **M3-03** (W2–3) — Test save and restore within a run. Verify that M persists across journeys when the emotion and fear histories reset. Supply M through the observation slot. Start each independent training run and held-out test sequence with empty memory.
- [ ] **M3-05** (W4) — Integrate route look-ahead with Member 1 and the crossing signal with Member 2. Verify that a repeat visit retrieves risk before reaching the segment and before a current hazard cue appears.
- [ ] **M3-06** (W5–7) — Train C with V zero and M enabled. Evaluate first and later visits against A, and compare D with B once those results are available.
- [ ] **M3-07** (W8) — Write the memory results. Provide a segment heatmap and compare approach speeds at remembered hazards and matched safe sites.

## Scope limits

- Leave the shared controller, reward, and training entry point to Member 1. Leave current-danger aggregation and vigilance to Member 2. Coordinate segment and encounter fields with Member 4.
- Keep hidden actors, future hazard triggers, and held-out visit outcomes out of policy inputs and memory initialization.
- Coordinate edits outside this role with the responsible member. Queue CARLA training on the shared GPU and use a unique output directory for each run.

## Handoff

Supply Member 4 the encounter ID, visibility time, trajectories, crossing area and exposure. Member 3 creates the hazard. Member 4 classifies the outcome once the encounter ends.

Give Member 1 a sample route, segment key, and expected M. Give Member 2 a visible crossing sample and Member 4 matching present and absent scenario records.

## Update this file after every completed task

As soon as a task is verified, mark its checkbox `[x]` and append a progress entry below. Record the actual check and result, plus a commit hash, file path, or run directory if available. Update **Current task** before starting the next task or ending the session. For partial or blocked work, leave the checkbox open and record the blocker and the next action.

### Progress log

Entry format — `YYYY-MM-DD | task ID | completed, in progress, or blocked | change and verification result | evidence | next action`

<!-- Append entries here in chronological order. -->
