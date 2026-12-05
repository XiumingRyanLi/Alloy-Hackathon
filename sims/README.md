# FrameSafe live MuJoCo sims

Live MuJoCo demos of the FrameSafe preflight gate. An Omron TM5-900 arm on a mobile base takes targets from a
simulated optical tracker following a probe or needle. Buttons inject frame faults (unit mismatch, latency,
occlusion, camera bump, knocked reference) so you can compare FrameSafe's gated command (blue) with a naive
integration (red). The scene streams as MJPEG in the browser.

**Everything is simulated.** No physical robot or tracker is involved.

- `framesafe_live2.py`: polished version. It has `--env mine` (a procedural mine tunnel and rock face) and
  `--env clinic` (a table phantom). It uses the real TM5-900 model when you pass `--tm-description`.
- `framesafe_live.py`: v1, with an approximate arm and the clinic scene only. Kept as a fallback.

## Run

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
