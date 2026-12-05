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
   Three identified beads (red, green, blue) provide 30 point correspondences
   across ten fitting poses; 12 points from four held-out poses must have less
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

This slice uses a synthetic camera-frame position stream with 0.15 mm Gaussian
noise and a fixed seeded probe sequence. Fault notifications are provided by
the fault injector. Automatic fault diagnosis, full orientation/hand-eye
calibration, learned probe selection, Alloy uploads, Antioch evaluation and
OpenAI commentary are not connected to this demo yet. The fitted transform
uses measured probe pairs; simulator camera truth only generates observations.

Each end effector carries a rigid asymmetric RGB bead triangle with 9 mm bead
radii. Named sites `optical_marker_red`, `optical_marker_green` and
`optical_marker_blue` supply synthetic camera-frame observations with shape
`(3, 3)` per pose (colour order R/G/B, XYZ columns). A calibration record has
shape `(14, 3, 3)` for observations and world marker positions. The bead centroid
coincides with `gripperframe`; known non-collinear offsets also recover the
tool's orientation by rigid point registration, displayed as an optical pose
frame after approval. The beads are visual targets and do not add collision
shapes or inertia. This is still synthetic 3D marker tracking, not RGB image
segmentation or RealSense depth processing.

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
