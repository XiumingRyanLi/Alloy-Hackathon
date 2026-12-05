"""Synthetic tracker commissioning using actual MuJoCo tool positions."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from framesafe.contract import load_contract
from framesafe.gate import CalibrationResult, ClusterReading, Tick
from framesafe.state import State, Workflow
from .tracker import OpticalTracker, MARKER_NAMES, PATTERN, TrackerObservation


def reading_from_observation(observation: TrackerObservation, scale: float) -> ClusterReading:
    """What the integration receives: the tracker's pose, in the units it is sent in."""
    return ClusterReading(
        observation.tracked, int(observation.visible.sum()), observation.rms_m,
        observation.rotation, None if not observation.tracked else observation.translation*scale,
        observation.timestamp_s,
    )


def fit_transform(sensor: np.ndarray, world: np.ndarray):
    """Fit world = scale * sensor @ rotation.T + translation; reject poor excitation."""
    x, y = sensor - sensor.mean(0), world - world.mean(0)
    singular = np.linalg.svd(x, compute_uv=False)
    if len(sensor) < 6 or singular[-1] < 0.002 or singular[-1] / singular[0] < 0.02:
        raise ValueError("Probe positions do not span three dimensions. Collect more motion.")
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    scale = np.sum(y * (x @ rotation.T)) / np.sum(x * x)
    translation = world.mean(0) - scale * sensor.mean(0) @ rotation.T
    return scale, rotation, translation


class CalibrationDemo:
    """Main-thread state machine. UI callbacks only enqueue actions."""

    def __init__(self, server, model, data, contract=None, recorder=None):
        self.server, self.model, self.data = server, model, data
        self.workflow = Workflow(contract or load_contract())
        self.recorder = recorder
        self.verdict = None
        self.tracker_hold = False
        self.reference_cluster = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                                   "base_reference_marker_cluster")
        self.reference_cluster_origin = (model.body_pos[self.reference_cluster].copy()
                                         if self.reference_cluster >= 0 else None)
        self.actions = deque()
        self.rng = np.random.default_rng(42)
        self.tool = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.markers = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"optical_marker_{c}")
                        for c in MARKER_NAMES]
        if min(self.markers) < 0:
            raise ValueError("Calibration requires the red, green and blue tool markers")
        self.camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tracking_camera")
        self.reference = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "fixed_reference")
        self.origin = model.body_pos[self.camera].copy()
        self.quat = model.body_quat[self.camera].copy()
        self.reference_origin = model.site_pos[self.reference].copy()
        self.target_cluster = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_marker_cluster")
        self.target_origin = model.body_pos[self.target_cluster].copy()
        self.occluder = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tracker_occluder")
        self.occluder_active = False
        self.tracker = OpticalTracker(model, data)
        cluster = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "optical_marker_cluster")
        self.tool_in_cluster = data.xmat[cluster].reshape(3, 3).T @ (
            data.site_xpos[self.tool]-data.xpos[cluster]
        )
        self.tracker_frames = {name: self.tracker.sample(name) for name in self.tracker.clusters}
        self.fk_at_sample = data.site_xpos[self.tool].copy()
        self.tracker_elapsed = 0.0
        self.sample_evidence = []
        self.home = data.qpos.copy()
        self.home_ctrl = data.ctrl.copy()
        self.arm_actuators = [
            i for i in range(model.nu)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").startswith("joint_")
            and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "")[6:].isdigit()
        ]
        if not self.arm_actuators:
            self.arm_actuators = [
                i for i in range(model.nu)
                if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                and model.jnt_type[model.actuator_trnid[i, 0]] == mujoco.mjtJoint.mjJNT_HINGE
            ]
        self.scale = 1.0
        self.visible = self.tracker_frames["tool"].tracked
        self.blocked = False
        self.running = False
        self.approved = False
        self.ever_calibrated = False
        self.accepted_pose = None
        self.estimate = (1.0, np.eye(3), np.zeros(3))
        self.samples = []
        self.probes = []
        self.status = "UNCONFIGURED — run calibration to establish the transform."
        self.result = "No calibration evidence yet."
        self.error_mm = 0.0
        self.trace = []
        self.round = 0
        self.started = time.monotonic()
        self.max_speed = np.deg2rad(8.0)
        self.max_acceleration = np.deg2rad(15.0)
        self.motion_start = data.ctrl.copy()
        self.motion_target = data.ctrl.copy()
        self.motion_time = 0.0
        self.motion_duration = 0.0
        self.settle_time = 0.0
        self.ghost = server.scene.add_icosphere(
            "/calibration/estimated_tool", radius=0.035, color=(245, 65, 65)
        )
        self.line = server.scene.add_line_segments(
            "/calibration/error", points=np.zeros((1, 2, 3), dtype=np.float32),
            colors=(245, 65, 65), line_width=5,
        )
        # Inspired by sims/framesafe_live2.py: contrast naive and gated poses.
        self.accepted_marker = server.scene.add_icosphere(
            "/calibration/accepted_tool", radius=0.025, color=(45, 125, 255), visible=False
        )
        self.tracked_frame = server.scene.add_frame(
            "/calibration/optically_localised_tool", axes_length=0.075,
            axes_radius=0.003, visible=False,
        )
        with server.gui.add_folder("Break My Calibration"):
            self.speed_control = server.gui.add_slider(
                "Max joint speed (deg/s)", min=2.0, max=15.0, step=1.0, initial_value=8.0
            )
            self.speed_control.on_update(
                lambda event: self.actions.append(("speed", float(event.target.value)))
            )
            self.panel = server.gui.add_markdown("")
            for label, action in [
                ("Run calibration / recover", "calibrate"),
                ("Bump RealSense camera", "camera"),
                ("Send millimetres", "units"),
                ("Block / restore tracking", "occlusion"),
                ("Move fixed reference", "reference"),
                ("Freeze tracker clock (stale)", "stale"),
                ("Reset challenge", "reset"),
            ]:
                button = server.gui.add_button(label)
                button.on_click(lambda _, action=action: self.actions.append(action))

    def marker_observations(self):
        observation = self.tracker_frames["tool"]
        if not observation.tracked:
            return None
        world = self.data.site_xpos[self.markers].copy()
        sensor = observation.points_camera_m.copy()*self.scale
        world[~observation.visible] = np.nan
        return sensor, world

    def observation(self):
        observation = self.tracker_frames["tool"]
        if not observation.tracked:
            return None
        tool_camera = observation.rotation @ self.tool_in_cluster+observation.translation
        return tool_camera*self.scale, self.data.site_xpos[self.tool].copy()

    def begin(self):
        if not self.visible or self.blocked:
            self.status = "PAUSED — restore tracking or reset the moved reference first."
            return
        if not self.workflow.start_calibration(self.data.time):
            self.status = "PAUSED — reference integrity latched; Reset challenge before recalibrating."
            return
        self.round += 1
        self.approved = False
        self.started = time.monotonic()
        self.samples = []
        self.sample_evidence = []
        self.probes = []
        # Frozen deterministic baseline. Ten fit poses, four unseen validation poses.
        rng = np.random.default_rng(18)
        for _ in range(14):
            q = self.home_ctrl.copy()
            for i in self.arm_actuators:
                q[i] += rng.uniform(-0.18, 0.18)
                if self.model.actuator_ctrllimited[i]:
                    lo, hi = self.model.actuator_ctrlrange[i]
                    q[i] = np.clip(q[i], lo + 0.02, hi - 0.02)
            self.probes.append(q)
        self.running = True
        self.probe_index = 0
        self.probe_elapsed = 0.0
        self.start_motion(self.probes[0])
        self.status = "TESTING — collecting robot/tool and synthetic tracker pairs."
        self.result = "Validation poses are excluded from transform fitting."

    def finish(self):
        sensor = np.array([s[0] for s in self.samples])
        world = np.array([s[1] for s in self.samples])
        try:
            valid = np.isfinite(sensor).all(axis=-1)
            candidate = fit_transform(sensor[:10][valid[:10]], world[:10][valid[:10]])
            scale, rotation, translation = candidate
            predicted = scale * sensor @ rotation.T + translation
            errors = np.linalg.norm(predicted - world, axis=-1)
            heldout = float(np.nanmax(errors[10:]))
            result = CalibrationResult(
                float(scale), rotation, translation, int(valid[:10].sum()), heldout,
                reading_from_observation(self.tracker_frames["base_reference"], self.scale),
            )
            verdict = self.workflow.calibration_result(result, self.data.time)
            if self.recorder is not None:
                self.recorder.set_calibration(result, verdict)
            passed = verdict.action == "follow"
            if passed:
                self.estimate = candidate
                self.approved = True
                self.ever_calibrated = True
            self.status = (f"{self.workflow.state.value} — gate: {verdict.diagnosis}"
                           + ("" if passed else f" (failed: {', '.join(verdict.failed)})"))
            self.result = (
                f"Fit RMS: {np.sqrt(np.nanmean(errors[:10] ** 2))*1000:.2f} mm · "
                f"held-out max: {heldout*1000:.2f} mm\n\n"
                f"14 probes · {time.monotonic()-self.started:.1f} s · "
                f"sensor-to-metre scale: {scale:.6f}"
            )
            record = dict(round=self.round, approved=passed, fit_poses=10, fit_points=int(valid[:10].sum()),
                          heldout_poses=4, heldout_points=int(valid[10:].sum()), heldout_max_m=heldout,
                          marker_ids=list(MARKER_NAMES), tracker_frames=self.sample_evidence,
                          scale=scale, rotation=rotation.tolist(), translation=translation.tolist(),
                          gate_verdict=verdict.to_dict(), contract_version=self.workflow.contract.version,
                          observations=[[p.tolist() if np.isfinite(p).all() else None for p in pose] for pose in sensor],
                          marker_positions_world=[[p.tolist() if np.isfinite(p).all() else None for p in pose] for pose in world])
            out = Path("recordings/calibration")
            out.mkdir(parents=True, exist_ok=True)
            (out / f"round-{time.time_ns()}.json").write_text(json.dumps(record, indent=2))
        except ValueError as exc:
            self.abort_calibration()
            self.status = "PAUSED — insufficient observability."
            self.result = str(exc)
        self.running = False
        self.start_motion(self.home_ctrl)

    def abort_calibration(self):
        """An interrupted probe run is evidence of nothing: report zero coverage to the gate."""
        if self.workflow.state is State.TESTING:
            failed = CalibrationResult(float("nan"), np.eye(3), np.zeros(3), 0, float("inf"), None)
            self.workflow.calibration_result(failed, self.data.time)

    def start_motion(self, target):
        self.motion_start = self.data.ctrl.copy()
        self.motion_target = np.array(target, dtype=float).copy()
        delta = float(np.max(np.abs(
            self.motion_target[self.arm_actuators] - self.motion_start[self.arm_actuators]
        )))
        # Quintic minimum-jerk curve: peak normalized speed 1.875, acceleration 5.774.
        self.motion_duration = max(
            0.5, 1.875 * delta / self.max_speed,
            np.sqrt(5.774 * delta / self.max_acceleration),
        )
        self.motion_time = 0.0
        self.settle_time = 0.0

    def advance_motion(self, dt):
        """Run at the MuJoCo physics rate so setpoints never jump at render frames."""
        self.tracker_elapsed += dt
        if self.tracker_elapsed >= 1/60:
            self.tracker_elapsed %= 1/60
            if not self.tracker_hold:  # Stale fault: the tracker stops publishing new frames.
                self.tracker_frames = {name: self.tracker.sample(name) for name in self.tracker.clusters}
                # Robot FK from the same instant as the tracker frame, so arm motion
                # between sample and gate tick cannot look like a calibration error.
                self.fk_at_sample = self.data.site_xpos[self.tool].copy()
            self.visible = self.tracker_frames["tool"].tracked
        if self.motion_time < self.motion_duration:
            self.motion_time = min(self.motion_duration, self.motion_time + dt)
            u = self.motion_time / self.motion_duration
            blend = 10*u**3 - 15*u**4 + 6*u**5
            self.data.ctrl[:] = self.motion_start + blend * (self.motion_target-self.motion_start)
            return
        if not self.running:
            return
        self.settle_time += dt
        joint_ids = self.model.actuator_trnid[self.arm_actuators, 0]
        actual = self.data.qpos[self.model.jnt_qposadr[joint_ids]]
        speed = self.data.qvel[self.model.jnt_dofadr[joint_ids]]
        settled = (
            np.max(np.abs(actual-self.motion_target[self.arm_actuators])) < 0.025
            and np.max(np.abs(speed)) < 0.035
        )
        if self.settle_time >= 0.35 and settled:
            pair = self.marker_observations()
            if pair is None:
                self.running = False
                self.abort_calibration()
                self.status = "PAUSED — fewer than three tool beads visible; reposition tracker."
                return
            self.samples.append(pair)
            self.sample_evidence.append({name: frame.evidence() for name, frame in self.tracker_frames.items()})
            self.probe_index += 1
            if self.probe_index == len(self.probes):
                self.finish()
            else:
                self.start_motion(self.probes[self.probe_index])
        elif self.settle_time > 4.0:
            self.running = False
            self.abort_calibration()
            self.motion_duration = 0.0
            self.status = "PAUSED — joint did not settle; inspect collision geometry."

    def action(self, action):
        if isinstance(action, tuple) and action[0] == "speed":
            self.max_speed = np.deg2rad(action[1])
            self.start_motion(self.motion_target)
            return
        if action in ("calibrate", "reset"):
            if self.running:  # Restarting mid-run: close the old run so TESTING cannot stick.
                self.abort_calibration()
            self.running = False
            self.motion_duration = 0.0
        else:
            if self.running:  # A fault during probing invalidates this calibration run.
                self.running = False
                self.motion_duration = 0.0
                self.abort_calibration()
            if self.recorder is not None:
                self.recorder.mark_fault(self.data.time, action)
        # Faults only change the simulated world; the gate must notice them itself.
        if action == "calibrate":
            self.begin()
        elif action == "camera":
            self.model.body_pos[self.camera] += self.rng.uniform(-0.18, 0.18, 3)
            old = Rotation.from_quat(self.model.body_quat[self.camera][[1, 2, 3, 0]])
            new = Rotation.from_rotvec(self.rng.uniform(-0.25, 0.25, 3)) * old
            self.model.body_quat[self.camera] = new.as_quat()[[3, 0, 1, 2]]
        elif action == "units":
            self.scale = 1000.0 if self.scale == 1 else 1.0
        elif action == "occlusion":
            self.occluder_active = not self.occluder_active
            if self.occluder_active:
                self.model.geom_pos[self.occluder] = (
                    self.data.xpos[self.camera]+self.data.site_xpos[self.tool]
                )/2
                self.model.geom_quat[self.occluder] = Rotation.from_matrix(
                    self.data.xmat[self.camera].reshape(3, 3)
                ).as_quat()[[3, 0, 1, 2]]
            else:
                self.model.geom_pos[self.occluder] = (0, 0, -5)
        elif action == "reference":
            self.model.site_pos[self.reference] += (0.08, 0.04, 0.02)
            self.model.body_pos[self.target_cluster] += (0.08, 0.04, 0.02)
            if self.reference_cluster >= 0:  # Displace the base-reference beads the gate watches.
                self.model.body_pos[self.reference_cluster] += (0.03, 0.0, 0.0)
        elif action == "stale":
            self.tracker_hold = not self.tracker_hold
        elif action == "reset":
            self.model.body_pos[self.camera] = self.origin
            self.model.body_quat[self.camera] = self.quat
            self.model.site_pos[self.reference] = self.reference_origin
            self.model.body_pos[self.target_cluster] = self.target_origin
            if self.reference_cluster >= 0:
                self.model.body_pos[self.reference_cluster] = self.reference_cluster_origin
            self.model.geom_pos[self.occluder] = (0, 0, -5)
            self.occluder_active = False
            self.tracker_hold = False
            self.scale, self.blocked = 1.0, False
            self.approved = False
            self.ever_calibrated = False
            self.accepted_pose = None
            self.workflow.reset(self.data.time)
            self.start_motion(self.home_ctrl)
            self.status = "UNCONFIGURED — challenge reset. Run calibration."
            self.result = "No calibration approved for this round."

    def gate_tick(self):
        """Hand this frame's tracker evidence and the robot's FK tool pose to the gate."""
        if self.running:
            return
        observed = self.observation()
        tick = Tick(
            float(self.data.time),
            {name: reading_from_observation(frame, self.scale) for name, frame in self.tracker_frames.items()},
            None if observed is None else observed[0],
            self.fk_at_sample.copy(),
        )
        before = self.workflow.state
        self.verdict = self.workflow.tick(tick)
        self.approved = self.workflow.may_act
        if self.recorder is not None:
            self.recorder.observe(tick.now_s, self.workflow.state, self.verdict,
                                  commanded=self.workflow.may_act)
            self.recorder.sample(tick, self.workflow.state, self.verdict)
        if self.workflow.state is not before or self.workflow.state in (State.PAUSED, State.REVALIDATE):
            failed = ", ".join(self.verdict.failed)
            self.status = (f"{self.workflow.state.value} — gate: {self.verdict.diagnosis}"
                           + (f" (failed: {failed})" if failed else ""))

    def tick(self, dt):
        while self.actions:
            self.action(self.actions.popleft())
        self.gate_tick()
        if self.visible:
            sensor, world = self.observation()
            scale, rotation, translation = self.estimate
            predicted = scale * sensor @ rotation.T + translation
            self.error_mm = float(np.linalg.norm(predicted - world) * 1000)
            self.ghost.position = predicted
            self.ghost.color = (245, 65, 65)
            self.line.points = np.array([[world, predicted]], dtype=np.float32)
            if self.workflow.may_act:  # Only gate-approved data reaches the consumer.
                self.accepted_pose = predicted.copy()
                pose_rotation = rotation @ self.tracker_frames["tool"].rotation
                self.tracked_frame.position = predicted
                self.tracked_frame.wxyz = Rotation.from_matrix(pose_rotation).as_quat()[[3, 0, 1, 2]]
        self.tracked_frame.visible = self.accepted_pose is not None
        self.ghost.visible = self.visible and self.ever_calibrated
        self.line.visible = self.visible and self.ever_calibrated
        self.accepted_marker.visible = self.accepted_pose is not None
        if self.accepted_pose is not None:
            self.accepted_marker.position = self.accepted_pose
            self.accepted_marker.color = (45, 125, 255) if self.approved else (245, 175, 45)
        self.panel.content = (
            f"**{self.status}**\n\n"
            f"Live tool alignment error: **{self.error_mm:.1f} mm**\n\n"
            f"Probe: {len(self.samples)}/14 · Tracking: {'visible' if self.visible else 'occluded'}\n\n"
            f"Command speed cap: {np.rad2deg(self.max_speed):.0f}°/s · eased motion\n\n"
            "Optical clusters: **4 beads; minimum 3 visible**.\n\n"
            + "\n\n".join(
                f"{name}: {int(frame.visible.sum())}/4 · "
                + (f"RMS {frame.rms_m*1000:.2f} mm" if frame.tracked else "MISSING")
                for name, frame in self.tracker_frames.items()
            ) + "\n\n"
            f"{self.result}\n\n"
            "**Red:** naive pose using the last transform, even after a fault. "
            "**Blue:** accepted pose after validation. **Amber:** last accepted pose held during a fault. "
            "Pose markers compare interpretations; arm motion remains the calibration probe routine. "
            f"Gate: Device Contract v{self.workflow.contract.version} · state **{self.workflow.state.value}**. "
            "Tracker observations are simulated. Fault buttons only change the simulated world; "
            "the FrameSafe gate diagnoses them from tracker data and robot kinematics. "
            "Learned probe selection is not implemented yet."
        )
