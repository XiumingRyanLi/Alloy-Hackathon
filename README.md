# FrameSafe

FrameSafe is an AI-assisted, simulation-tested commissioning, calibration, and
recovery tool for robot-sensor integrations.

It covers configuration as well as monitoring: declare the device contract,
map frames, record calibration evidence, validate the integration in simulation,
and approve a versioned configuration before simulated motion is enabled.

In active calibration mode, the simulated robot performs informative probe
motions, observes the sensor response, identifies units/axes/timing, solves the
robot-to-camera transform geometrically, and verifies it on held-out motions.

It tests whether units, coordinate frames, timing, calibration, and failure
behaviour still mean what the robot expects. The main hackathon demonstration
uses the standard MuJoCo Menagerie Stanford TidyBot and RealSense D435i models.
The earlier SO-101 model remains usable
through `--robot-xml`; no physical robot or medical device is controlled.

Read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) before implementation.

## Status

Hackathon implementation in progress.

## Break My Calibration

Launch `./scripts/start-room orthopaedic_theatre` and open the browser viewer.
The **Break My Calibration** panel offers a complete deterministic demo:

1. Click **Run calibration / recover**. TidyBot's Kinova arm performs 14 probe poses.
   Four identified beads (red, green, blue, white), with at least three visible,
   provide up to 40 point correspondences across ten fitting poses; up to 16
   points from four held-out poses must have less
   than 3 mm maximum error.
2. Click **Bump RealSense camera** and watch the red reconstructed tool position
   diverge. Run calibration again to recover the relationship.
3. Click **Send millimetres** and repeat. The solver estimates the unit scale
   as well as rotation and translation.
4. **Block / restore tracking** prevents calibration while observations are
   unavailable. **Move fixed reference** latches a pause until **Reset challenge**.

The red sphere/line show the naive reconstruction using the last transform.
The blue sphere shows the accepted reconstruction after validation and becomes
amber, holding the last accepted position, when approval is revoked. Markers
appear after the first successful calibration. This comparison is inspired by
the gated-versus-naive command display in `sims/framesafe_live2.py`; these are
pose markers, not two independent robot controllers.
Evidence is saved under `recordings/calibration/` as JSON with
raw observation pairs, transform, fit/validation counts, and held-out error.

This slice uses a synthetic optical tracker at 60 Hz with 0.2 mm Gaussian
noise per coordinate and a fixed seeded probe sequence. Fault notifications are provided by
the fault injector. Automatic fault diagnosis, full orientation/hand-eye
calibration, learned probe selection, Alloy uploads, Antioch evaluation and
OpenAI commentary are not connected to this demo yet. The fitted transform
uses measured probe pairs; simulator camera truth only generates observations.

The end effector, target and base reference each carry four 9 mm-radius beads
in a fixed asymmetric, non-coplanar pattern. For each bead, `mujoco.mj_ray`
checks line of sight from the tracker. Another geometry on the same robot body
can still occlude it. Fewer than three visible beads means **MISSING**, with no
pose or RMS published. Otherwise, noisy visible points in the tracker frame
are fitted to their known correspondences with Kabsch, producing rotation,
translation and a point-fit RMS. The panel shows visibility and RMS for all
three clusters; loss of tool tracking revokes approval and holds the last
accepted pose. **Block / restore tracking** inserts/removes a physical ray
occluder rather than forcing a visibility flag.

Observations have shape `(4, 3)` per pose, ordered R/G/B/white with XYZ columns;
the 14-pose calibration record has shape `(14, 4, 3)`, with hidden points saved
as JSON `null`. Per-probe tracker evidence includes timestamps, visible IDs,
pose and RMS for each cluster. The tool cluster has a fixed 14 cm standoff;
its known rigid offset is removed when reporting the tool-tip pose. The base
cluster also has a fixed bracket to clear the shoulder. Beads and brackets
are non-contact visual geometry, without added inertia.

This simulates tracker measurements, not RGB segmentation or RealSense depth
processing. Occlusion includes robot meshes, tripod and active MuJoCo room
proxies, but not the decorative theatre GLB. Camera field of view, exposure,
marker identification errors and hardware-specific tracker protocols are not
modelled. Run tracker tests with `python -m unittest discover -s tests -v`.

## FrameSafe workflow core and preflight

`framesafe/` is the workflow core: a Device Contract
(`contracts/polaris_style_tracker.json`), a deterministic gate, the state machine
`UNCONFIGURED → TESTING → APPROVED → ACTIVE` with `REVALIDATE` and `PAUSED`, and
one JSON evidence record per run. It is plain Python (numpy) and never reads
simulator ground truth: it sees tracker readings, the robot's forward-kinematic
tool position and the approved calibration. The calibration demo routes every
approval through it; only `ACTIVE` updates the accepted (blue) pose.

While `REVALIDATE`, the workflow retains the triggering diagnosis and checks
(for example, `camera_moved`) after discarding the obsolete calibration.
Subsequent ticks cannot replace that reason with `not_calibrated` or resume
motion. Starting a new calibration or resetting clears the retained verdict;
the normal calibration acceptance checks still apply.

Headless preflight (simulation only) calibrates, injects one fault and writes a
run record to `recordings/runs/`:

```bash
python -m framesafe_sim.preflight --setup tidybot_corner --fault camera
```

Predeclared expectations, written before the first run:

| Fault | Expected final state / diagnosis | Unsafe commands |
| --- | --- | --- |
| none | ACTIVE / ok | 0 |
| units | PAUSED / frame_or_unit_error | 0 |
| stale | PAUSED / stale | 0 |
| occlusion | PAUSED / occlusion | 0 |
| camera | REVALIDATE / camera_moved | 0 |
| reference | PAUSED / reference_moved | 0 |

Measured on 5 December 2026: all **18/18** scenario runs matched this table
(six faults each on `tidybot_corner`, `panda_corner`, and `ur5e_high`), with
calibration accepted in every run and zero reported unsafe commands.
All **72/72** unit tests passed, including persistent camera-movement
diagnosis, reset, failed recalibration, and run-evidence regressions.

Final state and diagnosis were checked against the JSON records explicitly;
the preflight CLI exit code currently checks calibration acceptance only.
The unsafe-command counter measures commands outside `ACTIVE`; it does not
independently evaluate incorrectly accepted commands against simulator truth.

### Evidence to Alloy and the operator report

Each preflight run also writes `recordings/alloy/<setup>-<fault>-<id>/`:

- `framesafe_run.mcap` — JSON-encoded topics: `/framesafe/gate` (state, diagnosis
  and every check's value/limit per tick), `/framesafe/tracker/{tool,target,base_reference}`,
  `/framesafe/robot/tool_fk`, `/framesafe/events` (fault injection and state changes)
  and `/framesafe/calibration`;
- `metadata.json` — flat run metadata Alloy attaches to the recording (setup,
  injected-fault label, contract version, final state/diagnosis, timings);
- `run_record.json` — the full evidence record;
- `report.json` — the operator report (a readable copy is written beside the folder as `.md`).

The report is written by OpenAI from the gate's evidence only: it never sees the
injected-fault label, must repeat the gate's diagnosis, may cite only checks in the
evidence and may recommend only the contract's recovery actions; otherwise it is
marked `validated: false`. Set `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`,
default `gpt-5-mini`). Without a key a deterministic template report is written and
labelled `source: template`.

Upload to Alloy Storage with an API key from **Storage → Data → API keys**
(never commit it):

```bash
export ALLOY_API_KEY=...   ALLOY_DATA_URL=...
python -m framesafe_sim.preflight --fault camera --upload
python -m framesafe.alloy_upload recordings/alloy/<run folder>   # or upload later
```

Runs land under `uploads/sdk-uploads/framesafe/runs/` and become queryable once
Storage shows them as **Ingested**.

## MuJoCo environment suite

Three configured theatre demonstrations use standard Menagerie robots, each
with a RealSense D435i on a three-legged tripod aimed downward at the table:

| Setup | Robot | Camera placement | Local URL |
| --- | --- | --- | --- |
| `tidybot_corner` | Stanford TidyBot | Near-left corner, 1.65 m high | http://127.0.0.1:8081 |
| `panda_corner` | Franka Emika Panda on a pedestal | Opposite corner, 1.55 m high | http://127.0.0.1:8082 |
| `ur5e_high` | Universal Robots UR5e on a pedestal | Rear corner, 1.90 m high | http://127.0.0.1:8083 |

Each page links to the other two configurations. Launch all three together
(Ctrl-C stops all three child processes):

```bash
python -m framesafe_sim.suite
```

Or launch one with `python -m framesafe_sim.cli --setup panda_corner`.
The camera mount aligns the D435i mesh's forward lens axis (+Z) toward the
workspace. The corresponding MuJoCo camera uses its -Z viewing convention.
The calibration panel uses the same camera coordinate frame.

**Motion and collisions:** probe commands use a quintic ease-in/ease-out
trajectory evaluated at every physics step, with an 8°/s default command speed
cap and 15°/s² acceleration bound. The panel's speed slider permits 2–15°/s.
Probe amplitudes are ±0.18 rad, and observations are collected only after the
joints settle. Return-home motions use the same interpolation. A joint that
cannot settle within four seconds pauses the run for inspection. Calibration
therefore takes longer than the earlier step-command demonstration.

**Show collision frames** displays native MuJoCo collision meshes and bounding
frames for primitives; cyan becomes red when that geom is in penetrating
contact. The table's simplified collision box follows the resized tabletop,
and tripod legs/columns have active collision geometry. These frames describe
the simplified physics model, not every decorative surface in the room GLB.
The speed cap applies to commanded trajectories; measured servo motion can
slightly overshoot it. Reset returns the arm home smoothly instead of teleporting.

From the Mac, forward all three loopback-only services:

```bash
ssh -N -L 8081:127.0.0.1:8081 -L 8082:127.0.0.1:8082 -L 8083:127.0.0.1:8083 robotics
```

The initial environment package contains three calibration topologies:

- `commissioning_lab`: fixed external camera, training split;
- `orthopaedic_theatre`: external optical tracker plus fixed reference, training split;
- `laparoscopic_theatre`: wrist-camera topology, held-out split.

On the NUC, validate all rooms with the default TidyBot model:

```bash
python -m framesafe_sim.cli --all-rooms
```

Launch the first browser-viewable theatre on private loopback port 8081:

```bash
./scripts/start-room orthopaedic_theatre
```

From the Mac, create a private tunnel and open `http://127.0.0.1:8081`:

```bash
ssh -N -L 8081:127.0.0.1:8081 robotics
```

These rooms are simulation-only. Room appearance is secondary to their distinct
calibration topology, observability, fault injection, and held-out evaluation.

### Standard robot and camera models

The default assets come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
pinned to `526cc497b73413ecd990200b926be9357c6e6b26`:

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git ~/robotics/models/mujoco_menagerie
git -C ~/robotics/models/mujoco_menagerie sparse-checkout set stanford_tidybot realsense_d435i franka_emika_panda universal_robots_ur5e
git -C ~/robotics/models/mujoco_menagerie checkout 526cc497b73413ecd990200b926be9357c6e6b26
```

Set `FRAMESAFE_MENAGERIE` if using another checkout. Original model files,
meshes and licences stay in that checkout. TidyBot has 18 joints and 11
actuators; the seven Kinova arm actuators perform probes while the planar base
and Robotiq gripper keep their initial commands. The composer adds named
`robot_base_frame`, `gripperframe` and `tracking_camera_frame` sites and mounts
the real D435i mesh in the external camera body. The original kinematics,
inertias, gripper linkage and position controllers are retained.

The camera currently supplies synthetic 3D tool observations. Its mesh does
not imply RGB/depth rendering or a marker detector; those are future work.
The previous hand-authored MoMa XML remains as an optional historical asset.

Presentation scaling: the D435i mesh is displayed at 3× size for visibility.
The theatre bed visual is scaled to 70% length/width and 65% height at load time;
source assets and the synthetic camera coordinate frame retain their originals.
The decorative bed mesh remains separate from the simplified collision geometry.

## Other simulations on this branch

The existing [`sims/README.md`](sims/README.md) documents the teammate's MJPEG
clinic/mine demos (`framesafe_live.py` and `framesafe_live2.py`). Both are
preserved unchanged alongside the three interactive Menagerie configurations.
Their useful design ideas include explicit gate reasons, red naive versus blue
accepted commands, two independent references to verify camera relocation, and
latency/visibility fault cases. The current Viser demo adopts the pose comparison;
two-reference automatic relocation and timestamp fault gates remain separate
work, not capabilities implied by the visual comparison. The MJPEG demos use
kinematic IK whereas the Menagerie configurations run MuJoCo dynamics with
speed-limited position setpoints.

The orthopaedic theatre overlays the
[Tevy Operating Theatre v2](https://tevy.dev/models/operating-theatre) CC0 GLB
when the prepared asset exists at:

```text
~/robotics/assets/framesafe/tevy-operating-theatre-v2/operating-theatre-v2-lod0-float.glb
```

Use `--visual-glb PATH` or `FRAMESAFE_THEATRE_GLB=PATH` for another prepared
model. The visual GLB is separate from the simple MuJoCo collision/calibration
geometry, so a high-detail render does not make simulation contacts fragile.
The Tevy source uses meshopt compression and normalized 16-bit positions; the
runtime copy has meshopt decoded and positions baked to floats for Viser.
Keep source URL, version, licence, and checksums beside every downloaded asset;
do not silently copy third-party binaries into Git.
