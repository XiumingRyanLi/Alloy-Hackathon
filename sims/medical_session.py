"""Interactive viewing and measured before/probe/after commissioning demo."""

import json
import math
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import time

import mujoco
import numpy as np

from framesafe_sim.tracker import kabsch
from sims import framesafe_live2 as live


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
        a.gate.reset()
        self.original = live.T_ROBOT_CAMERA @ live.T(live.rot_z(8), (.05, -.025, .01))
        self.estimate = self.original.copy()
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
        a.world.frame(self.sim_time)
        self.update_status()

    def begin_probe(self):
        a = self.app
        if abs(self.shift-self.shift_goal) > 1e-5:
            self.message = "Wait for the tracker tripod to finish moving, then start the probe."
            return
        if a.world.fault != "none":
            self.message = "Clear the injected fault before probing."
            return
        self.approved = False
        self.probing = True
        self.phase = "PROBING"
        self.message = "Moving through 14 probe poses. Ten fit the transform; four independently validate it."
        self.probe_index = 0
        self.samples = []
        self.before_mm = self.after_mm = self.fit_rms_mm = None
        self.original = self.estimate.copy()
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
        if mask.sum() < 3:
            self.probing = False
            self.phase = "PAUSED"
            self.message = "Probe stopped: fewer than three end-effector beads are visible. Reposition the tracker and retry."
            return
        self.samples.append(dict(camera=camera[mask].copy(), world=world[mask].copy(),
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
        rotation, translation, rms = kabsch(sensor, world)
        test_camera = np.concatenate([s["camera"] for s in self.samples[10:]])
        test_world = np.concatenate([s["world"] for s in self.samples[10:]])
        before = test_camera @ self.original[:3, :3].T+self.original[:3, 3]
        after = test_camera @ rotation.T+translation
        self.before_mm = float(np.max(np.linalg.norm(before-test_world, axis=1))*1000)
        self.after_mm = float(np.max(np.linalg.norm(after-test_world, axis=1))*1000)
        self.fit_rms_mm = float(rms*1000)
        self.evidence = dict(fit_pose_count=10, held_out_pose_count=4,
                            before_max_mm=self.before_mm, after_max_mm=self.after_mm,
                            fit_rms_mm=self.fit_rms_mm, rotation=rotation.tolist(),
                            translation_m=translation.tolist(),
                            samples=[dict(camera_m=s["camera"].tolist(), world_m=s["world"].tolist(),
                                          time_s=s["time_s"], visible=s["visible"], joints=s["joints"])
                                     for s in self.samples])
        if self.after_mm >= 3.:
            self.phase = "FAILED"
            self.message = "Held-out error exceeds 3 mm. The candidate transform was rejected."
            return
        self.estimate = live.T(rotation, translation)
        self.app.gate.reset()
        self.app.gate.cal = self.estimate.copy()
        self.app.gate.cal_ver = "probe-validated"
        self.approved = True
        self.phase = "CORRECTED"
        self.message = "Probe complete. The fitted frame passed four held-out poses. Compare the red and blue frames."

    def action(self, name):
        a = self.app
        if name == "reset":
            self.reset()
        elif name == "probe":
            if not self.probing:
                self.begin_probe()
        elif name in ("tracker_left", "tracker_right"):
            self.original = self.estimate.copy()
            self.shift_goal = float(np.clip(self.shift_goal+(-.05 if name.endswith("left") else .05), -.20, .20))
            self.probing = self.approved = False
            self.phase = "REVALIDATE"
            self.message = "Tracker tripod translated. The old transform is stale; run the probe to correct it."
            self.before_mm = self.after_mm = self.fit_rms_mm = None
            self.samples = []
            self.probe_index = 0
            a.velocity[:] = 0
        elif name in ("before", "after", "both"):
            self.view_mode = name
        elif name == "animate":
            a.world.animate = not a.world.animate
        elif name == "cutaway":
            a.render_option.geomgroup[1] = not a.render_option.geomgroup[1]
        elif name == "clear":
            # Clear transient faults without teleporting the physical tracker.
            a.world.set_fault("none")
            a.gate.reset()
            a.gate.cal = self.estimate.copy()
            self.approved = False
            self.phase = "REVALIDATE"
            self.message = "Fault cleared. Run a new probe to validate this setup."
        elif name in ("occlusion", "stale", "ref_displaced", "unit_mismatch"):
            a.world.set_fault(name)
            a.gate.units = 1. if name == "unit_mismatch" else .001
            self.approved = self.probing = False
            self.phase = "PAUSED"
            self.message = {"occlusion":"Instrument blocked; no valid pose.",
                            "stale":"Tracking samples are 250 ms old.",
                            "ref_displaced":"Table reference moved; setup requires revalidation.",
                            "unit_mismatch":"Millimetres were interpreted as metres."}[name]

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
        self.gate_result = None
        if self.approved:
            result = a.gate.step(self.frame)
            self.gate_result = result
            if result["state"] in ("PAUSED", "BLOCKED", "REVALIDATING"):
                self.approved = False
                self.phase = "REVALIDATE"
                self.message = result["detail"]
            elif result["cmd"] is not None and a.world.animate:
                a.ik(result["cmd"]+live.HOVER, dt=dt)
                mujoco.mj_forward(a.m, a.d)
        self.update_status()

    def update_status(self):
        a = self.app
        reading = a.world.measurements.get("needle", {})
        self.before_pose = self.after_pose = self.truth_pose = None
        old_error = new_error = None
        if reading.get("tracked"):
            pose = live.T(p=np.array(reading["position_camera_mm"])*.001)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, np.array(reading["quaternion_wxyz"]))
            pose[:3, :3] = rotation.reshape(3,3)
            self.before_pose = self.original @ pose
            self.truth_pose = a.world.needle(self.sim_time)
            old_error = float(np.linalg.norm(self.before_pose[:3,3]-self.truth_pose[:3,3])*1000)
            if self.approved:
                self.after_pose = self.estimate @ pose
                new_error = float(np.linalg.norm(self.after_pose[:3,3]-self.truth_pose[:3,3])*1000)
                self.last_good = self.after_pose.copy()
        a.status = dict(phase=self.phase, message=self.message, approved=self.approved,
                        probing=self.probing, probe_index=self.probe_index, probe_total=14,
                        tracker_shift_cm=round(self.shift*100,1), tracker_goal_cm=round(self.shift_goal*100,1),
                        tracker_moving=abs(self.shift-self.shift_goal)>1e-5,
                        before_mm=self.before_mm, after_mm=self.after_mm, fit_rms_mm=self.fit_rms_mm,
                        live_before_mm=old_error, live_after_mm=new_error,
                        tracking=a.world.measurements, view_mode=self.view_mode,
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
