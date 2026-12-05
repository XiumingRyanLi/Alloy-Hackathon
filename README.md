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
recreates the thesis setup: an OMRON LD-60 + TM5-700 mobile manipulator observed
by an NDI Polaris Vega optical tracker. The earlier SO-101 model remains usable
through `--robot-xml`; no physical robot or medical device is controlled.

Read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) before implementation.

## Status

Hackathon implementation in progress.

## Break My Calibration

Launch `./scripts/start-room orthopaedic_theatre` and open the browser viewer.
The **Break My Calibration** panel offers a complete deterministic demo:

1. Click **Run calibration / recover**. The TM arm performs 14 probe poses.
   Ten measured tool positions fit a sensor-to-world similarity transform;
   four held-out positions must have less than 3 mm maximum error.
2. Click **Bump Polaris camera** and watch the red reconstructed tool position
   diverge. Run calibration again to recover the relationship.
3. Click **Send millimetres** and repeat. The solver estimates the unit scale
   as well as rotation and translation.
4. **Block / restore tracking** prevents calibration while observations are
   unavailable. **Move fixed reference** latches a pause until **Reset challenge**.

The green/red sphere and connecting line show the estimated tool position and
alignment error. Evidence is saved under `recordings/calibration/` as JSON with
raw observation pairs, transform, fit/validation counts, and held-out error.

This slice uses a synthetic Polaris position stream with 0.15 mm Gaussian
noise and a fixed seeded probe sequence. Fault notifications are provided by
the fault injector. Automatic fault diagnosis, full orientation/hand-eye
calibration, learned probe selection, Alloy uploads, Antioch evaluation and
OpenAI commentary are not connected to this demo yet. The fitted transform
uses measured probe pairs; simulator camera truth only generates observations.

## MuJoCo environment suite

The initial environment package contains three calibration topologies:

- `commissioning_lab`: fixed external camera, training split;
- `orthopaedic_theatre`: external optical tracker plus fixed reference, training split;
- `laparoscopic_theatre`: wrist-camera topology, held-out split.

On the NUC, validate all rooms with the default MoMa model:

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

### Robot and tracker model

`assets/models/omron_moma_tm5_700.xml` is a controllable, six-joint simulation
proxy of the thesis platform. It uses the published LD-60 envelope and TM5-700
kinematic dimensions. The theatre's Polaris Vega proxy uses NDI's published
591 × 103 × 106 mm envelope and exposes `polaris_vega_frame`; the MoMa exposes
`moma_base_frame` and `gripperframe`. These named frames are the calibration
contract used by FrameSafe.

The proxies are not manufacturer CAD and are not suitable for clinical,
clearance, collision-safety, or certification decisions. Techman publishes BSD
licensed TM5-700 descriptions in `TechmanRobotInc/tmr_ros2`; official OMRON
LD-60 CAD requires an OMRON download account. See
[`assets/models/README.md`](assets/models/README.md) for provenance.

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
