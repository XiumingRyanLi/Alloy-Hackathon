# FrameSafe Workflow Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Device Contract, deterministic gate, state machine and run-evidence record, wired into the existing MuJoCo calibration demo and a headless preflight command.

**Architecture:** New pure-Python package `framesafe/` (numpy only, no MuJoCo). The sim (`framesafe_sim/calibration.py`) converts tracker frames into `Tick`s, hands them to a `Workflow`, and only treats the tool pose as accepted while `Workflow.may_act` is true. A headless `framesafe_sim/preflight.py` drives the same demo without Viser and writes a run record.

**Tech Stack:** Python 3.12, numpy, unittest (repo convention: `python -m unittest discover -s tests`), MuJoCo only in `framesafe_sim/`.

**Spec:** `docs/superpowers/specs/2026-12-05-workflow-core-design.md`

## Global Constraints

- `framesafe/` must not import `mujoco`, `viser` or anything in `framesafe_sim/`.
- The gate never reads simulator ground truth (camera pose, injected fault label); the label only goes into the record.
- Missing/unparseable data → `pause` (fail closed).
- Simulation only; never command physical hardware.
- Do not commit `recordings/`, secrets or large outputs (`recordings/` is already git-ignored).
- Sim tracker reports metres, so the example contract declares `sensor_units: "m"`; the demo's "Send millimetres" fault multiplies sensor data by 1000, giving a solved scale ≈ 0.001.

## Review Focus

- Base reference occluded by the arm during normal motion → `pause` with `reference_unverifiable`, not a crash (test in Task 2).
- First tick after approval has no previous timestamp → freshness uses age only (test in Task 2).
- Contract JSON missing a field or with `sensor_units: "cm"` → `ContractError` naming the field (test in Task 1).
- Calibration with NaN rows (hidden beads) in the record → `from_record` ignores them, does not raise (test in Task 2).
- Transient pause (occlusion) clears → returns to `ACTIVE` without recalibration; `reference_moved` pause does **not** (test in Task 3).

---

### Task 1: Device Contract

**Files:**
- Create: `framesafe/__init__.py`, `framesafe/contract.py`, `contracts/polaris_style_tracker.json`
- Test: `tests/test_contract.py`

**Interfaces:**
- Produces: `DeviceContract` (frozen dataclass) with fields `name: str, sensor_units: str ("m"|"mm"), quaternion_order: str ("wxyz"|"xyzw"), frames: dict[str,str], rate_hz: float, max_age_s: float, min_visible_beads: int, max_rms_m: float, heldout_tol_m: float, min_fit_points: int, scale_tol: float, reference_tol_m: float, agreement_tol_m: float, required_clusters: tuple[str,...], recovery_actions: tuple[str,...]`; properties `expected_scale -> float` (m→1.0, mm→0.001) and `version -> str` (first 12 hex of sha256 of canonical sorted JSON); `contract_from_dict(d) -> DeviceContract`, `load_contract(path) -> DeviceContract`, `ContractError(ValueError)`, `DEFAULT_CONTRACT_PATH`.

Example contract values: name `"polaris-style optical tracker (simulated)"`, sensor_units `"m"`, quaternion_order `"wxyz"`, frames `{"sensor":"tracking_camera","robot_base":"robot_base_frame","tool":"gripperframe","reference":"base_reference_marker_cluster"}`, rate_hz 60, max_age_s 0.1, min_visible_beads 3, max_rms_m 0.001, heldout_tol_m 0.003, min_fit_points 24, scale_tol 0.01, reference_tol_m 0.005, agreement_tol_m 0.005, required_clusters `["tool","base_reference"]`, recovery_actions `["revalidate","pause"]`.

- [ ] **Step 1: Write failing tests** — `test_loads_example` (loads `DEFAULT_CONTRACT_PATH`, `expected_scale == 1.0`, `len(version) == 12`); `test_version_changes_with_content` (changing `max_age_s` changes `version`); `test_missing_field_raises` (`ContractError` message contains `"max_age_s"`); `test_bad_units_raises` (`sensor_units="cm"` → `ContractError` containing `"sensor_units"`); `test_mm_scale` (`expected_scale == 0.001`).
- [ ] **Step 2:** `python -m unittest tests.test_contract -v` → FAIL (import error).
- [ ] **Step 3:** Implement `framesafe/contract.py` and the JSON file.
- [ ] **Step 4:** Re-run → PASS.
- [ ] **Step 5:** `git add framesafe contracts tests/test_contract.py && git commit -m "Add Device Contract schema and example tracker contract"`

### Task 2: Deterministic gate

**Files:**
- Create: `framesafe/gate.py`
- Test: `tests/test_gate.py`

**Interfaces:**
- Consumes: `DeviceContract`.
- Produces:
  - `Check(name: str, passed: bool, value: float|None, limit: float|None)`; `Verdict(action: str, diagnosis: str, checks: list[Check])` with `to_dict()`. Actions: `"follow"|"revalidate"|"pause"`. Diagnoses: `"ok","not_calibrated","insufficient_coverage","heldout_error","units_mismatch","occlusion","poor_fit","stale","reference_unverifiable","reference_moved","camera_moved","frame_or_unit_error"`.
  - `ClusterReading(tracked: bool, visible_count: int, rms_m: float|None, rotation: np.ndarray|None, translation: np.ndarray|None, timestamp_s: float)`.
  - `CalibrationResult(scale: float, rotation: np.ndarray, translation: np.ndarray, fit_points: int, heldout_max_m: float, reference: ClusterReading|None)`; `CalibrationResult.from_record(record: dict) -> CalibrationResult` reading the demo's JSON keys `scale, rotation, translation, fit_points, heldout_max_m` and the last probe's `tracker_frames[-1]["base_reference"]` (`position_camera_m`, `rotation_camera`, `rms_m`, `visible_ids`, `timestamp_s`).
  - `Tick(now_s: float, clusters: dict[str, ClusterReading], tool_sensor: np.ndarray|None, tool_fk_world: np.ndarray)` — `tool_sensor` is the tool-tip in sensor units as received.
  - `evaluate_calibration(contract, result) -> Verdict`
  - `evaluate_tick(contract, calibration: CalibrationResult|None, tick: Tick, last_timestamp_s: float|None) -> Verdict`

Calibration rules (all reported as checks; first failing in this order sets diagnosis, action `pause`): `fit_points >= min_fit_points` (`insufficient_coverage`), `heldout_max_m <= heldout_tol_m` (`heldout_error`), `|scale/expected_scale - 1| <= scale_tol` (`units_mismatch`), reference present and tracked (`reference_unverifiable`). All pass → `follow`, `ok`.

Tick rules, in order:
1. `calibration is None` → pause `not_calibrated`.
2. Each required cluster: not tracked or `visible_count < min_visible_beads` → pause `reference_unverifiable` if it is `base_reference`, else `occlusion`; `rms_m > max_rms_m` → pause `poor_fit`.
3. Tool cluster `now_s - timestamp_s > max_age_s`, or `timestamp_s <= last_timestamp_s` when that is not None → pause `stale`.
4. Agreement: `e = ‖scale·R·tool_sensor + t − tool_fk_world‖`; reference shift `d = scale·‖ref_now.translation − cal.reference.translation‖`.
   - `e ≤ agreement_tol` and `d ≤ reference_tol` → follow `ok`
   - `e ≤ agreement_tol` and `d > reference_tol` → pause `reference_moved`
   - `e > agreement_tol`, `d > reference_tol`, and corrected agreement holds → revalidate `camera_moved`, where the corrected tool point is `p_old = R0·R1ᵀ·(tool_sensor − t1) + t0` (R0,t0 = reference at calibration, R1,t1 = reference now) and corrected error uses the same `scale·R·p_old + t`.
   - otherwise → pause `frame_or_unit_error`.

- [ ] **Step 1: Write failing tests** with a helper building a calibrated identity setup (scale 1, R=I, t=0, reference at (0.3,0,0), tool at (0.1,0.2,0.5) with fk equal):
  - `test_calibration_ok`; `test_calibration_units_mismatch` (scale 0.001 → `units_mismatch`); `test_calibration_heldout` (0.004 → `heldout_error`); `test_calibration_coverage` (fit_points 10); `test_from_record_ignores_nan_rows` (record whose `observations` contain `null` rows loads without error and keeps `scale`).
  - `test_tick_follow`; `test_tick_not_calibrated`; `test_tick_tool_occluded` (`occlusion`); `test_tick_reference_occluded` (`reference_unverifiable`); `test_tick_poor_fit` (rms 0.002); `test_tick_stale_age` (age 0.2 s); `test_tick_stale_repeat` (timestamp equal to last); `test_tick_first_tick_no_last` (last None, fresh → follow).
  - `test_tick_camera_moved`: apply a rigid motion (rotate 10° about z, shift (0.05,−0.02,0.01)) to both the tool sensor point and the reference pose; expect `revalidate`, `camera_moved`.
  - `test_tick_reference_moved`: shift only the reference by 0.03 m → `pause`, `reference_moved`.
  - `test_tick_units_runtime`: multiply tool_sensor and reference translation by 1000 → `pause`, `frame_or_unit_error`.
- [ ] **Step 2:** `python -m unittest tests.test_gate -v` → FAIL.
- [ ] **Step 3:** Implement `framesafe/gate.py`.
- [ ] **Step 4:** Re-run → PASS.
- [ ] **Step 5:** Commit `"Add deterministic calibration and per-tick gate with fault diagnosis"`.

### Task 3: Workflow state machine

**Files:**
- Create: `framesafe/state.py`
- Test: `tests/test_state.py`

**Interfaces:**
- Consumes: gate API from Task 2.
- Produces: `State(str, Enum)` with `UNCONFIGURED, TESTING, APPROVED, ACTIVE, REVALIDATE, PAUSED`; `Workflow(contract)` with attributes `state, calibration, last_verdict, transitions: list[dict]`, property `may_act -> bool` (`state is ACTIVE`), and methods `start_calibration(now_s) -> bool`, `calibration_result(result, now_s) -> Verdict`, `tick(tick) -> Verdict`, `reset(now_s) -> None`. `TRANSIENT = {"occlusion","poor_fit","stale"}`.

Rules: `start_calibration` refused (returns False) while latched; otherwise → TESTING and clears calibration. `calibration_result` only in TESTING: follow → APPROVED (stores calibration), else PAUSED. `tick` in TESTING/UNCONFIGURED returns the verdict without changing state. In APPROVED/ACTIVE: follow → ACTIVE, revalidate → REVALIDATE (calibration revoked), pause → PAUSED; diagnosis `reference_moved` or `reference_unverifiable` sets the latch. In PAUSED with a TRANSIENT last diagnosis and calibration still held: follow → ACTIVE. Otherwise PAUSED/REVALIDATE stay until `start_calibration` or `reset`. `reset` → UNCONFIGURED, clears calibration and latch. Every state change appends `{time_s, from, to, diagnosis}` to `transitions`. `tick` tracks `last_timestamp_s` from the tool cluster.

- [ ] **Step 1: Write failing tests:** `test_happy_path` (UNCONFIGURED→TESTING→APPROVED→ACTIVE, `may_act`); `test_failed_calibration_pauses`; `test_occlusion_then_resume` (Review Focus); `test_reference_moved_latches` (stays PAUSED after a good tick; `start_calibration` returns False; `reset` clears); `test_camera_moved_needs_revalidation` (REVALIDATE, `may_act` False, good ticks do not resume, recalibration does); `test_transitions_logged`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS.
- [ ] **Step 5:** Commit `"Add FrameSafe workflow state machine"`.

### Task 4: Run evidence record

**Files:**
- Create: `framesafe/evidence.py`
- Test: `tests/test_evidence.py`

**Interfaces:**
- Consumes: `DeviceContract`, `Verdict`, `CalibrationResult`, `State`.
- Produces: `RunRecorder(contract, setup: str)` with `mark_fault(now_s, label: str)`, `set_calibration(result, verdict)`, `observe(now_s, state, verdict, commanded: bool)`, `finish() -> dict`, `save(directory=Path("recordings/runs")) -> Path`.

`observe` appends a timeline entry `{time_s, state, action, diagnosis, failed_checks: [names]}` only when `(state, diagnosis)` changes, and counts `unsafe_commands` when `commanded` and state is not ACTIVE. `finish()` returns `{"schema":"framesafe.run/1","contract":…,"contract_version":…,"setup":…,"injected_fault":{label,time_s}|None,"calibration":{…,"verdict":…}|None,"timeline":[…],"metrics":{"fault_to_diagnosis_s","fault_to_resume_s","unsafe_commands","final_state","final_diagnosis"}}`. fault_to_diagnosis = first timeline entry after the fault whose diagnosis ≠ "ok"; fault_to_resume = first later entry with state ACTIVE; both `None` if not reached.

- [ ] **Step 1: Write failing tests:** `test_timeline_dedupes`; `test_unsafe_commands_counted`; `test_fault_timings`; `test_save_roundtrip` (writes to a temp dir, JSON reloads with `schema == "framesafe.run/1"`).
- [ ] **Step 2–4:** fail → implement → pass.
- [ ] **Step 5:** Commit `"Add FrameSafe run evidence record"`.

### Task 5: Wire the gate into the calibration demo

**Files:**
- Modify: `framesafe_sim/calibration.py` (`__init__`, `finish`, `advance_motion`, `action`, `tick`, panel text)
- Test: `tests/test_sim_bridge.py`

**Interfaces:**
- Consumes: everything above.
- Produces (in `framesafe_sim/calibration.py`): `reading_from_observation(obs: TrackerObservation, scale: float) -> ClusterReading` (translation × scale, visible_count = `obs.visible.sum()`); `CalibrationDemo.__init__(server, model, data, contract=None, recorder=None)`; new attribute `self.workflow`; new action `"stale"` toggling `self.tracker_hold` (when held, `advance_motion` stops resampling tracker frames).

Changes: `begin()` calls `workflow.start_calibration` and refuses (PAUSED message) if it returns False. `finish()` builds `CalibrationResult` (reference = `reading_from_observation` of the base_reference frame at the last probe) and calls `workflow.calibration_result`; `self.approved` mirrors `state is APPROVED/ACTIVE`; the JSON file still gets written, plus `gate_verdict`. `tick()` builds a `Tick` (tool_sensor from `observation()`, all clusters via `reading_from_observation(…, self.scale)`, `now_s = data.time`), calls `workflow.tick`, sets `self.approved = workflow.may_act`, and only updates `accepted_pose` when `may_act`. Fault buttons call `recorder.mark_fault` when a recorder exists and no longer write approval/status themselves; status line = `workflow.state` + diagnosis + failed check names. The `"reference"` action additionally shifts `base_reference_marker_cluster` body_pos by (0.03, 0.0, 0.0) so the gate can see it. Add a "Freeze tracker clock (stale)" button mapped to `"stale"`.

- [ ] **Step 1: Write failing test** `test_reading_from_observation` using a `TrackerObservation` built by hand: scale 1000 multiplies translation, `visible_count` counts True entries, untracked → `tracked False`, translation None.
- [ ] **Step 2–4:** fail → implement → pass; also run `python -m unittest discover -s tests -v` (existing tracker tests must still pass).
- [ ] **Step 5:** Commit `"Route calibration demo decisions through the FrameSafe gate"`.

### Task 6: Headless preflight command

**Files:**
- Create: `framesafe_sim/preflight.py`
- Modify: `README.md` (short "Preflight" section listing the command and that it is simulated)

**Interfaces:**
- Consumes: `CalibrationDemo`, `RunRecorder`, model loading as in `framesafe_sim/cli.py` (`load_model`, `ROOMS`, `CONFIGURATIONS`, `configure_room`, `DEFAULT_MENAGERIE`).
- Produces: `python -m framesafe_sim.preflight --setup tidybot_corner [--fault none|units|stale|occlusion|camera|reference] [--seconds 6] [--out recordings/runs]`; `run_preflight(setup: str, fault: str, seconds: float, out: Path) -> dict`.

Uses a `_NullServer` stub whose `scene.add_*` and `gui.add_*` return objects that accept any attribute assignment and `on_click`/`on_update`, and whose `gui.add_folder` is a context manager. Loop: queue `"calibrate"`, step physics exactly like `viewer.run_browser` (advance_motion per physics step, `tick(1/30)` per 1/30 s) until state leaves TESTING (timeout 300 sim-seconds → record and exit 1), run 1 s, inject the fault (`camera`, `units`, `occlusion`, `reference`, `stale`), run `--seconds`, `recorder.observe` every tick with `commanded = workflow.may_act`, save, print one line: `setup fault → final_state/final_diagnosis, fault_to_diagnosis_s, unsafe_commands, path`.

Predeclared expectations (write into README before running): none → ACTIVE/ok; units → PAUSED/frame_or_unit_error; stale → PAUSED/stale; occlusion → PAUSED/occlusion; camera → REVALIDATE/camera_moved; reference → PAUSED/reference_moved. unsafe_commands = 0 in all.

- [ ] **Step 1:** Implement `preflight.py` and the README section.
- [ ] **Step 2:** On a machine with the Menagerie checkout: run all six faults; compare with the predeclared table; record results as-is in the README (no changing expectations).
- [ ] **Step 3:** Commit `"Add headless FrameSafe preflight runner"`.
