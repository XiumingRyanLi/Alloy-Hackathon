# FrameSafe workflow core — design

Owner subsystem: **Device Contract and deterministic validation** (Alloy evidence
and OpenAI report follow in later rounds, built on the record defined here).

## Why

The `sims` branch already simulates the optical tracker, runs active calibration
and injects faults, but every decision is an inline `if` inside the viewer's
`CalibrationDemo` class with hard-coded limits (3 mm, ≥3 beads). There is no
Device Contract, no freshness check, no explicit state machine, no structured
verdict, and nothing Alloy or OpenAI can consume. PROJECT_CONTEXT.md requires
deterministic checks to be the safety authority and sensed state to change the
robot's action.

## Goals

- A Device Contract loaded from JSON that holds every limit the gate uses.
- A deterministic gate that turns one tick of tracker evidence into a verdict
  with machine-readable reasons, and diagnoses which fault class is present.
- A calibration acceptance check (held-out error, coverage, unit scale vs contract).
- The state machine `UNCONFIGURED → TESTING → APPROVED → ACTIVE`, plus
  `REVALIDATE` and `PAUSED`, with fail-closed transitions.
- One JSON evidence record per run (contract, calibration, verdict timeline,
  injected-fault label kept separate from the diagnosis) — the unit Alloy will store.
- The live calibration demo uses the gate instead of its inline checks.
- A headless `preflight` command that runs calibration + one named fault and
  writes the evidence record, for the fault sweep.

## Non-goals (this round)

Alloy upload, OpenAI drafting/report, Antioch, learned policy, new faults
beyond the five priority ones, UI redesign.

## Anti-goals

- The gate must never read simulator ground truth (camera pose, fault label)
  to reach a verdict. Ground truth is only written into the record as a label.
- No silent pass: missing or unparseable data → PAUSED.

## Approaches considered

- **A. Separate pure-Python core (`framesafe/`), sim calls it — chosen.**
  Testable without MuJoCo, no collisions with the teammate's files, one clean
  record for Alloy/OpenAI. Costs a small hook in `calibration.py`.
- B. Extend `CalibrationDemo` in place — fastest to see, but tangles rules with
  UI, conflicts with the teammate, hard to run headless.
- C. Offline analysis of recorded JSON only — rejected: the gate would not
  change the robot's action.

## Design

Package `framesafe/` (numpy only, no MuJoCo import):

- `contract.py` — `DeviceContract` dataclass + `load(path)`; example
  `contracts/polaris_style_tracker.json`. Fields: sensor units (`m`|`mm`),
  quaternion order, frame names (tracker, robot base, tool, reference),
  rate_hz, max_age_s, min_visible_beads, max_rms_m, heldout_tol_m,
  min_fit_points, scale_tol (relative), reference_tol_m, agreement_tol_m,
  required clusters, allowed recovery actions. Contract version = hash of its JSON.
- `gate.py` —
  - `evaluate_calibration(contract, result) -> Verdict`: held-out max ≤ tol,
    fit points ≥ min, solved scale matches the contract's declared units
    (m → 1.0, mm → 0.001) within scale_tol, else `units_mismatch`.
  - `evaluate_tick(contract, calibration, tick) -> Verdict`, checks in order,
    first hard failure wins but all reasons are reported:
    1. calibration approved;
    2. required clusters tracked with ≥ min beads and RMS ≤ max (`occlusion` / `poor_fit`);
    3. freshness: now − timestamp ≤ max_age, timestamps strictly increasing (`stale`);
    4. agreement: tool pose from forward kinematics vs tracker tool pose mapped
       through the approved transform, within agreement_tol;
    5. reference check, comparing the base-reference cluster now vs at calibration
       (in tracker frame), to diagnose an agreement failure:
       - reference moved and the rigid motion it implies restores tool
         agreement → `camera_moved` → REVALIDATE (recoverable);
       - reference moved but tool agreement still holds → `reference_moved` → PAUSED;
       - reference missing → `reference_unverifiable` → PAUSED;
       - agreement fails and the reference does not explain it → `frame_or_unit_error` → PAUSED.
  - `Verdict` = action (`follow` | `revalidate` | `pause`), diagnosis label,
    list of `{check, passed, value, limit}`.
- `state.py` — `Workflow` state machine driven by verdicts and operator events
  (`start_calibration`, `calibration_result`, `tick`, `reset`). Only `ACTIVE`
  lets the consumer act; any material change (contract edit, revalidate verdict)
  drops out of ACTIVE.
- `evidence.py` — `RunRecord` builder → JSON in `recordings/runs/`:
  contract + version, calibration result and verdict, verdict timeline
  (time, state, action, diagnosis, failed checks), injected fault label,
  timings (fault → diagnosis, recoverable fault → resume), counters
  (unsafe commands issued while not ACTIVE must be 0).

Sim integration (small, in teammate's code):

- `calibration.py` `finish()` calls `evaluate_calibration`; `tick()` builds a
  tick from `tracker_frames` + FK tool pose and calls `evaluate_tick`; the panel
  shows the gate's state and reasons; the blue "accepted" pose only updates in ACTIVE.
- `framesafe_sim/preflight.py` — headless: build the configured scene, run the
  14-probe calibration without Viser, optionally inject one fault
  (`units|stale|occlusion|camera|reference`), run N ticks, write the run record,
  print a one-line summary. `stale` is injected by delaying tracker frames
  (the demo has no stale button today).

## Testing

- Unit tests for contract loading, calibration acceptance, every diagnosis
  branch and the state machine, using synthetic numbers (run on the Mac).
- Replay test: feed an existing `recordings/calibration/*.json` through
  `evaluate_calibration` if one is available.
- On the sim machine: `preflight` for each of the five faults plus a clean run;
  expected verdicts predeclared in the test table before running.

## Left to the builder

Exact default numbers in the example contract (start from the demo's 3 mm,
3 beads, 60 Hz; max_age 0.1 s; reference_tol 5 mm), file layout of tests,
summary line format.
