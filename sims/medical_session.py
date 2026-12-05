"""Interactive viewing and measured before/probe/after commissioning demo."""

import json
import math
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time

import mujoco
import numpy as np

from framesafe_sim.tracker import kabsch
from framesafe_sim.tracker import MARKER_NAMES
from sims import framesafe_live2 as live
from sims.frame_diagnosis import fit_mapping, diagnose


class MedicalSession:
    def __init__(self, app):
        self.app = app
        self.home = app.d.qpos.copy()
        self.stand_ids = [app.m.geom(n).id for n in ("tracker_stand", "tracker_leg_0", "tracker_leg_1", "tracker_leg_2")]
        self.stand_home = app.m.geom_pos[self.stand_ids].copy()
        self.sim_time = 0.
        self.reset()

    def reset(self):
        a = self.app
        a.world.set_fault("none")
        a.world.animate = False
        a.world.camera_axes = np.eye(3)
        a.world.probe_axes = np.eye(3)
        a.world.unit_multiplier = 1.
        a.gate.reset()
        self.original = live.T_ROBOT_CAMERA @ live.T(live.rot_z(8), (.05, -.025, .01))
        self.estimate = self.original.copy()
        self.camera_estimate = self.original.copy()
        self.camera_rotation = self.original[:3,:3].copy()
        self.camera_position = self.original[:3,3].copy()
        self.camera_axes = np.eye(3)
        self.probe_axes = np.eye(3)
        self.coordinate_scale = 1.
        self.roll = 0.
        self.failed_ticks = 0
        self.fault_pending = False
        self.events = []
        self.diagnosis = dict(title="Frame not yet verified", confirmed=False,
                              summary="Run the probe to identify the camera transform and axis conventions.",
                              corrections=[], ambiguities=[])
        self.monitor_error_mm = None
        self.phase = "WRONG FRAME"
        self.message = "The red tool frame uses an incorrect transform. Run the probe to measure and correct it."
        self.approved = False
        self.probing = False
        self.samples = []
        self.probe_index = 0
        self.before_mm = self.after_mm = self.fit_rms_mm = None
        self.view_mode = "both"
        self.shift = 0.
        self.shift_goal = 0.
        self.last_good = None
        self.evidence = None
        a.m.geom_pos[self.stand_ids] = self.stand_home
        a.d.qpos[:] = self.home
        a.velocity[:] = 0
        self.motion_start = self.home.copy()
        self.motion_target = self.home.copy()
        self.motion_elapsed = 0.
        self.motion_duration = 0.
        self.frame = a.world.frame(self.sim_time)
        self.sample_valid = False
        self.update_status()

    def begin_probe(self):
        a = self.app
        if abs(self.shift-self.shift_goal) > 1e-5:
            self.message = "Wait for the tracker tripod to finish moving, then start the probe."
            return
        if not self.observable():
            self.message = "Restore fresh tracking of the probe and both references before probing."
            return
        self.approved = False
        self.probing = True
        self.phase = "PROBING"
        self.message = "Moving through 14 probe poses. Ten fit the transform; four independently validate it."
        self.probe_index = 0
        self.samples = []
        self.before_mm = self.after_mm = self.fit_rms_mm = None
        self.original = self.estimate.copy()
        self.events.append(dict(time_s=self.sim_time, event="Probe started", detail="10 fit poses + 4 held-out poses"))
        self.probes = []
        offsets = [(0,.08,0), (.10,.08,0), (-.10,.08,0), (0,-.08,0),
                   (.06,0,.10), (-.06,0,-.10), (.08,-.06,.06), (-.08,.06,-.06),
                   (0,.10,-.06), (0,-.10,.06), (.05,.05,.08), (-.05,-.05,-.08),
                   (.07,-.04,-.07), (-.07,.04,.07)]
        for offset in offsets:
            q = self.home.copy()
            q[:3] += offset
            q = np.clip(q, a.m.jnt_range[:, 0], a.m.jnt_range[:, 1])
            self.probes.append(q)
        self.move_to(self.probes[0])

    def move_to(self, target):
        self.motion_start = self.app.d.qpos.copy()
        self.motion_target = target.copy()
        distance = float(np.max(np.abs(target-self.motion_start)))
        self.motion_duration = max(1., 1.875*distance/np.radians(8),
                                   math.sqrt(5.8*distance/np.radians(15)))
        self.motion_elapsed = 0.

    def sample_probe(self):
        mask, camera, world = self.app.world.raw_markers["end_effector"]
        if not self.observable():
            self.probing = False
            self.phase = "PAUSED"
            self.message = "Probe stopped: fresh observations of the probe and both references are required."
            return
        reference_camera, reference_known = self.reference_pairs()
        self.samples.append(dict(camera=camera[mask].copy(), world=world[mask].copy(),
                                 reference_camera=reference_camera, reference_known=reference_known,
                                 time_s=self.sim_time, visible=mask.tolist(),
                                 joints=self.app.d.qpos.tolist()))
        self.probe_index += 1
        if self.probe_index < len(self.probes):
            self.move_to(self.probes[self.probe_index])
        else:
            self.finish_probe()

    def finish_probe(self):
        self.probing = False
        sensor = np.concatenate([s["camera"] for s in self.samples[:10]])
        world = np.concatenate([s["world"] for s in self.samples[:10]])
        centres = np.array([s["world"].mean(0) for s in self.samples[:10]])
        if np.linalg.svd(centres-centres.mean(0), compute_uv=False)[1] < .003:
            self.phase = "FAILED"
            self.message = "Probe motion was insufficient to validate the transform."
            return
        try:
            solution = fit_mapping(sensor, world)
            reference_solution = fit_mapping(
                np.concatenate([s["reference_camera"] for s in self.samples[:10]]),
                np.concatenate([s["reference_known"] for s in self.samples[:10]]))
        except ValueError as exc:
            self.phase = "FAILED"
            self.message = str(exc)
            return
        test_camera = np.concatenate([s["camera"] for s in self.samples[10:]])
        test_world = np.concatenate([s["world"] for s in self.samples[10:]])
        before = test_camera @ self.original[:3, :3].T+self.original[:3, 3]
        after = solution.apply(test_camera)
        self.before_mm = float(np.max(np.linalg.norm(before-test_world, axis=1))*1000)
        self.after_mm = float(np.max(np.linalg.norm(after-test_world, axis=1))*1000)
        self.fit_rms_mm = solution.rms_m*1000
        ref_camera = np.concatenate([s["reference_camera"] for s in self.samples[10:]])
        ref_known = np.concatenate([s["reference_known"] for s in self.samples[10:]])
        ref_error_mm = float(np.max(np.linalg.norm(reference_solution.apply(ref_camera)-ref_known,axis=1))*1000)
        finding = diagnose(solution, reference_solution, self.camera_rotation,
                           self.camera_position, self.camera_axes, self.probe_axes, self.coordinate_scale)
        finding["evidence"] = [f"End-effector fit RMS: {self.fit_rms_mm:.2f} mm",
                               f"Held-out end-effector max: {self.after_mm:.2f} mm (limit 3 mm)",
                               f"Held-out reference max: {ref_error_mm:.2f} mm (limit 3 mm)",
                               f"Camera correction: {finding['camera_shift_mm']:.1f} mm / {finding['camera_rotation_deg']:.1f}°",
                               f"Sensor-to-world handedness: {finding['handedness']}"]
        self.evidence = dict(fit_pose_count=10, held_out_pose_count=4,
                            before_max_mm=self.before_mm, after_max_mm=self.after_mm,
                            fit_rms_mm=self.fit_rms_mm, orthogonal=solution.orthogonal.tolist(),
                            scale=solution.scale, translation_m=solution.translation.tolist(),
                            reference_max_mm=ref_error_mm, diagnosis=finding,
                            samples=[dict(camera_m=s["camera"].tolist(), world_m=s["world"].tolist(),
                                          reference_camera=s["reference_camera"].tolist(),
                                          reference_known=s["reference_known"].tolist(),
                                          time_s=s["time_s"], visible=s["visible"], joints=s["joints"])
                                     for s in self.samples])
        if self.after_mm >= 3. or ref_error_mm >= 3.:
            self.phase = "FAILED"
            self.message = "Held-out error exceeds 3 mm. Reference geometry may have moved; correction rejected."
            self.diagnosis = dict(title="Reference / geometry inconsistent", confirmed=True,
                                  summary=self.message, evidence=finding["evidence"], corrections=[],ambiguities=[])
            return
        self.estimate = solution.matrix()
        self.camera_estimate = reference_solution.matrix()
        self.camera_rotation = np.array(finding["camera_rotation"])
        self.camera_position = np.array(finding["camera_position"])
        self.camera_axes = np.array(finding["camera_axes"])
        self.probe_axes = np.array(finding["probe_axes"])
        self.coordinate_scale = solution.scale
        self.diagnosis = finding
        self.approved = True
        self.fault_pending = False
        self.failed_ticks = 0
        self.phase = "CORRECTED"
        self.message = finding["title"]+". Correction passed all four held-out poses."
        self.events.append(dict(time_s=self.sim_time, event="Recovered", detail=self.message))

    def observable(self):
        return (self.sim_time-self.frame["t_capture"] <= .1 if hasattr(self,"frame") else True) and all(
            self.app.world.raw_markers[n][0].sum() >= 3 for n in ("needle","end_effector","base_ref","table_ref"))

    def reference_pairs(self):
        camera, known = [], []
        for name in ("base_ref","table_ref"):
            mask, points, _ = self.app.world.raw_markers[name]
            sites = [self.app.m.site(f"{name}_{c}").id for c in MARKER_NAMES]
            expected = live.REFS[name]
            camera.extend(points[mask])
            known.extend(self.app.m.site_pos[sites][mask]@expected[:3,:3].T+expected[:3,3])
        return np.array(camera), np.array(known)

    def detect(self, reason, detail):
        if self.phase=="FAILED":
            self.approved = False
            self.app.velocity[:] = 0
            return
        if not self.fault_pending:
            self.original = self.estimate.copy()
            self.before_mm = self.after_mm = self.fit_rms_mm = None
            self.probe_index = 0
            self.samples = []
            self.events.append(dict(time_s=self.sim_time,event="Failure detected",detail=detail))
            self.diagnosis = dict(title=reason, confirmed=False, summary=detail,
                                  evidence=[f"Measured frame disagreement: {self.monitor_error_mm:.1f} mm"]
                                  if self.monitor_error_mm is not None else [],corrections=[],ambiguities=[])
        self.fault_pending = True
        self.approved = False
        self.phase = "FAILURE DETECTED"
        self.message = detail+" Run the probe to identify and correct the frame."
        self.app.velocity[:] = 0

    def monitor(self):
        a = self.app
        self.sample_valid = False
        if not self.observable():
            self.detect("Tracking unavailable or stale", "Fresh probe and reference observations are missing.")
            return
        mask, points, known = a.world.raw_markers["end_effector"]
        residual = np.linalg.norm(points[mask]@self.estimate[:3,:3].T+self.estimate[:3,3]-known[mask],axis=1)
        ref, nominal = self.reference_pairs()
        ref_residual = np.linalg.norm(ref@self.camera_estimate[:3,:3].T+self.camera_estimate[:3,3]-nominal,axis=1)
        self.monitor_error_mm = float(max(np.max(residual),np.max(ref_residual))*1000)
        self.sample_valid = self.monitor_error_mm <= 3
        self.failed_ticks = self.failed_ticks+1 if self.monitor_error_mm>3 else 0
        if self.failed_ticks >= 3:
            self.detect("Coordinate-frame mismatch", "Observed probe/reference positions disagree with robot kinematics or the approved setup.")

    def action(self, name):
        a = self.app
        configuration_change = (name in ("tracker_left","tracker_right","camera_roll","clear",
                                          "occlusion","stale","ref_displaced","unit_mismatch")
                                or name.startswith(("camera_flip_","probe_flip_","camera_swap_","probe_swap_")))
        if configuration_change and self.probing:
            self.probing = self.approved = False
            self.phase = "PROBE INTERRUPTED"
            self.message = "Configuration changed during probing. Start a fresh probe."
        if name == "reset":
            self.reset()
        elif name == "probe":
            if not self.probing:
                self.begin_probe()
        elif name in ("tracker_left", "tracker_right"):
            self.shift_goal = float(np.clip(self.shift_goal+(-.05 if name.endswith("left") else .05), -.20, .20))
        elif name == "camera_roll":
            self.roll += 15.
        elif name.startswith(("camera_flip_","probe_flip_","camera_swap_","probe_swap_")):
            channel, operation, axes = name.split("_")
            matrix = np.eye(3)
            if operation == "flip" and axes in "xyz" and len(axes)==1:
                index = "xyz".index(axes)
                matrix[index,index] = -1
            elif operation == "swap" and axes in ("xy","xz","yz"):
                i,j = ("xyz".index(c) for c in axes)
                matrix[[i,j]] = matrix[[j,i]]
            else:
                raise ValueError("Unknown axis operation")
            attribute = channel+"_axes"
            setattr(a.world,attribute,matrix@getattr(a.world,attribute))
        elif name in ("before", "after", "both"):
            self.view_mode = name
        elif name == "animate":
            if self.approved:
                a.world.animate = not a.world.animate
        elif name == "cutaway":
            a.render_option.geomgroup[1] = not a.render_option.geomgroup[1]
        elif name == "clear":
            # Clear transient faults without teleporting the physical tracker.
            a.world.set_fault("none")
            a.world.camera_axes = np.eye(3)
            a.world.probe_axes = np.eye(3)
            a.world.unit_multiplier = 1.
        elif name == "unit_mismatch":
            a.world.unit_multiplier = 1000. if a.world.unit_multiplier==1 else 1.
        elif name in ("occlusion", "stale", "ref_displaced", "unit_mismatch"):
            a.world.set_fault(name)

    def view(self, command):
        cam = self.app.cam
        kind = command.get("kind")
        x, y = (float(np.clip(command.get(n, 0), -500, 500)) for n in ("x", "y"))
        if kind == "orbit":
            cam.azimuth -= x*.35
            cam.elevation = np.clip(cam.elevation-y*.25, -85, 15)
        elif kind == "pan":
            angle = np.radians(cam.azimuth)
            cam.lookat[:] += cam.distance*.001*np.array([-np.sin(angle)*x, np.cos(angle)*x, y])
        elif kind == "zoom":
            cam.distance = np.clip(cam.distance*np.exp(y*.0015), .65, 9.)
        elif kind == "preset":
            presets = dict(room=((.55,.25,1.1),4.2,115,-20),
                           tool=((.65,0,1.0),1.8,140,-28),
                           top=((.55,.15,.8),3.4,90,-80),
                           tracker=((1.0,-.6,1.15),2.7,160,-15))
            point, distance, azimuth, elevation = presets.get(command.get("name"), presets["room"])
            cam.lookat[:] = point
            cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation

    def step(self, dt):
        a = self.app
        self.sim_time += dt
        self.shift += float(np.clip(self.shift_goal-self.shift, -.04*dt, .04*dt))
        a.world.cam_true = live.T_ROBOT_CAMERA.copy()
        a.world.cam_true[:3,:3] = a.world.cam_true[:3,:3]@live.rot_z(self.roll)
        a.world.cam_true[0, 3] += self.shift
        a.m.geom_pos[self.stand_ids] = self.stand_home+np.array((self.shift,0,0))
        if self.probing:
            self.motion_elapsed += dt
            u = min(1., self.motion_elapsed/self.motion_duration)
            blend = 10*u**3-15*u**4+6*u**5
            a.d.qpos[:] = self.motion_start+blend*(self.motion_target-self.motion_start)
        self.frame = a.world.frame(self.sim_time)
        if self.probing and self.motion_elapsed >= self.motion_duration+.20:
            self.sample_probe()
        if not self.probing:
            self.monitor()
            if self.approved and self.sample_valid and a.world.animate:
                target, _ = self.pose("needle",self.estimate)
                a.ik(target[:3,3]+live.HOVER, dt=dt)
                mujoco.mj_forward(a.m, a.d)
        self.update_status()

    def pose(self, name, mapping):
        mask, points, _ = self.app.world.raw_markers[name]
        if mask.sum()<3:
            return None, None
        sites = [self.app.m.site(f"{name}_{c}").id for c in MARKER_NAMES]
        pattern = self.app.m.site_pos[sites].copy()
        if name=="end_effector":
            pattern -= self.app.m.site("tcp").pos
        corrected = points[mask]@mapping[:3,:3].T+mapping[:3,3]
        rotation, translation, rms = kabsch(pattern[mask],corrected)
        return live.T(rotation,translation), rms*1000

    def update_status(self):
        a = self.app
        self.before_pose = self.after_pose = self.truth_pose = None
        old_error = new_error = None
        self.before_pose, _ = self.pose("needle",self.original)
        if self.before_pose is not None:
            self.truth_pose = a.world.needle(self.sim_time)
            old_error = float(np.linalg.norm(self.before_pose[:3,3]-self.truth_pose[:3,3])*1000)
            if self.approved:
                self.after_pose, _ = self.pose("needle",self.estimate)
                new_error = float(np.linalg.norm(self.after_pose[:3,3]-self.truth_pose[:3,3])*1000)
                self.last_good = self.after_pose.copy()
        tracking = {}
        for name in a.world.raw_markers:
            matrix = self.estimate if name in ("needle","end_effector") else self.camera_estimate
            pose, rms = self.pose(name,matrix)
            tracking[name] = dict(visible=int(a.world.raw_markers[name][0].sum()),tracked=pose is not None,rms_mm=rms)
        a.status = dict(phase=self.phase, message=self.message, approved=self.approved,
                        probing=self.probing, probe_index=self.probe_index, probe_total=14,
                        tracker_shift_cm=round(self.shift*100,1), tracker_goal_cm=round(self.shift_goal*100,1),
                        tracker_moving=abs(self.shift-self.shift_goal)>1e-5,
                        before_mm=self.before_mm, after_mm=self.after_mm, fit_rms_mm=self.fit_rms_mm,
                        live_before_mm=old_error, live_after_mm=new_error,
                        tracking=tracking, view_mode=self.view_mode,
                        diagnosis=self.diagnosis, events=self.events[-8:], monitor_error_mm=self.monitor_error_mm,
                        can_probe=self.observable() and not self.probing and abs(self.shift-self.shift_goal)<1e-5,
                        sample_valid=self.sample_valid,
                        injected_controls=dict(camera_axes=a.world.camera_axes.tolist(),probe_axes=a.world.probe_axes.tolist(),
                                               unit_multiplier=a.world.unit_multiplier,camera_roll_deg=self.roll),
                        animate=a.world.animate, fault=a.world.fault, time_s=round(self.sim_time,2),
                        cutaway=not bool(a.render_option.geomgroup[1]),
                        viewpoint=dict(azimuth=float(a.cam.azimuth), elevation=float(a.cam.elevation),
                                       distance=float(a.cam.distance), lookat=a.cam.lookat.tolist()))

    def draw_frames(self, scene):
        def line(start, end, colour, radius=.004):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                               np.eye(3).ravel(), np.array((*colour,1.),dtype=np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, start, end)
            scene.ngeom += 1
        def frame(pose, colours):
            if pose is None:
                return
            for i in range(3):
                line(pose[:3,3],pose[:3,3]+pose[:3,i]*.12,colours[i])
        frame(self.truth_pose, [(0.2,.85,.45)]*3)
        if self.view_mode != "after":
            frame(self.before_pose, [(1.,.15,.18),(1.,.35,.25),(.85,.10,.4)])
            if self.before_pose is not None and self.truth_pose is not None:
                line(self.before_pose[:3,3],self.truth_pose[:3,3],(1.,.2,.25),.002)
        if self.view_mode != "before":
            frame(self.after_pose, [(.15,.55,1.),(.25,.75,1.),(.4,.4,1.)])
        for sample in self.samples:
            p = sample["world"].mean(0)
            line(p,p+np.array((0,0,.006)),(.95,.7,.15),.006)


def serve(app, host, port):
    page = Path(__file__).with_name("medical_ui.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                body, content_type = page, "text/html; charset=utf-8"
            elif self.path == "/state":
                with app.lock:
                    body = json.dumps(app.status, allow_nan=False).encode()
                content_type = "application/json"
            elif self.path == "/evidence":
                with app.lock:
                    body = json.dumps(app.session.evidence, allow_nan=False).encode()
                content_type = "application/json"
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        image = app.jpeg
                        if image:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "+str(len(image)).encode()+b"\r\n\r\n"+image+b"\r\n")
                        time.sleep(.05)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/control":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size < 4096:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(size))
                with app.lock:
                    if request.get("view"):
                        app.session.view(request["view"])
                    else:
                        app.session.action(request["action"])
                    app.session.update_status()
                self.send_response(204)
                self.end_headers()
            except (ValueError, KeyError, TypeError):
                self.send_error(400)

    ThreadingHTTPServer((host, port), Handler).serve_forever()
