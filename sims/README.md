# FrameSafe live MuJoCo sims

Live MuJoCo demos of the FrameSafe preflight gate. An Omron TM5-900 arm on a mobile base takes targets from a
simulated optical tracker following a probe or needle. Buttons inject frame faults (unit mismatch, latency,
occlusion, camera bump, knocked reference) so you can compare FrameSafe's gated command (blue) with a naive
integration (red). The scene streams as MJPEG in the browser.

**Everything is simulated.** No physical robot or tracker is involved.

- `framesafe_medical.py`: operating-theatre variant of v2, sharing its MJPEG
  interface, blue/red command comparison and fault buttons. Includes the TM5-900
  (when supplied), draped operating table and phantom, surgical light, monitor,
  cabinets, instrument trolley, and a downward-facing tracker on a tripod.

- `framesafe_live2.py`: polished version. It has `--env mine` (a procedural mine tunnel and rock face) and
  `--env clinic` (a table phantom). It uses the real TM5-900 model when you pass `--tm-description`.
- `framesafe_live.py`: v1, with an approximate arm and the clinic scene only. Kept as a fallback.

## Run

### Medical theatre (run from the repository root)

```bash
uv sync
git clone --depth 1 https://github.com/TechmanRobotInc/tmr_ros1 sims/tmr_ros1
uv run python -m sims.framesafe_medical --tm-description sims/tmr_ros1/tm_description --port 8084
```

Open http://127.0.0.1:8084/. On a headless CPU-only Linux server, prefix the
launch with `MUJOCO_GL=osmesa`; macOS defaults to GLFW. Omitting
`--tm-description` uses the existing approximate-arm fallback. For the NUC,
forward privately with `ssh -N -L 8084:127.0.0.1:8084 robotics`.

Four asymmetric RGB/white beads track each of the instrument, end effector,
robot-base reference and table reference. At 60 simulated samples/second,
MuJoCo rays determine visibility, 0.2 mm noise is added to visible coordinates,
and Kabsch estimates pose and fit RMS. Fewer than three visible beads gives
no pose. The page and `/state` expose counts and RMS. Occlusion buttons place
physical blocking geometry. Inter-reference bead distances independently
check consistency. The 3 mm gate threshold is unchanged.

The medical dashboard starts with an intentionally wrong transform and holds
the robot until an explicit **Run calibration probe**. The arm performs 14
small eased joint motions: ten fit a rigid camera-to-world transform using
ray-visible end-effector bead positions and forward kinematics; four held-out
poses measure maximum error before and after. A candidate passes only below
3 mm. `/evidence` exposes the measured pairs, joints, visibility, fit and
held-out results. The solver uses measured pairs, not the simulator's camera
transform. The initial error is an explicit seeded demonstration fault.

- Drag the scene to orbit, Shift/right-drag to pan, scroll to zoom. Keyboard
  arrows orbit and +/- zoom when the scene is focused. Presets include room,
  tool close-up, top and tracker views; hide walls for a cutaway view.
- **Left / right 5 cm** translates the entire tracker and tripod on world X
  with unchanged orientation, bounded to +/-20 cm. It invalidates approval
  and requires another explicit probe. Viewing controls do not move devices.
- Red is the old frame, blue the validated frame and green the known tool
  frame. Before/After/Overlay toggles make the comparison visible. Numerical
  before/after scores use the same four held-out poses; live tip error is
  reported separately using simulator truth as the evaluation oracle.
- **Run instrument demo** enables following after approval. Fault injection
  and tracker movement stop the approved flow. **Clear fault** requires a new
  probe; **Reset wrong-frame challenge** restarts the seeded demonstration.

Viewpoint and session state are shared by clients connected to this process.
Joint animation is kinematic IK capped at 8 degrees/second
and 15 degrees/second², not contact-dynamics control. Optical geometry models
line of sight only (no image processing/FOV model). Furniture is procedural;
the patient is a synthetic phantom. No AI diagnosis or trained policy is
connected. Render speed can slow simulated time on CPU machines.

Run `MUJOCO_GL=osmesa uv run python -m unittest discover -s tests -v` on
headless Linux, or omit `MUJOCO_GL=osmesa` on macOS.

### Original mine / clinic demos

```powershell
python -m venv .venv
.venv\Scripts\pip install mujoco==4.1.0 numpy pillow
git clone --depth 1 https://github.com/TechmanRobotInc/tmr_ros1
$env:MUJOCO_GL = "glfw"
.venv\Scripts\python framesafe_live2.py --env mine --tm-description tmr_ros1/tm_description --port 8080 --host 127.0.0.1
```

Then open http://localhost:8080/. Add `--snapshot snaps` to render one frame per fault and exit.

## Provenance

- Arm model: Techman TM5-900 (`tm5-900-nominal.urdf` and meshes) from
  [TechmanRobotInc/tmr_ros1](https://github.com/TechmanRobotInc/tmr_ros1), BSD-3, (c) Techman Robot Inc.
  It is not vendored here.
- The mobile base, optical tracker, mine tunnel and probe are procedural mock-ups. They are not manufacturer
  models or a real site.
- The tracker data is simulated (Polaris-style: mm, 60 Hz, 0.25 mm noise). This is a research demo and must
  not be used clinically.
