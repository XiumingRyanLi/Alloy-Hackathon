"""Medical theatre with the live2 renderer and geometric diagnosis/recovery.

Run from repository root: python -m sims.framesafe_medical --port 8084
"""

import argparse
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "egl")
import mujoco
import numpy as np

from sims import framesafe_live2 as live
from framesafe_sim.tracker import PATTERN, MARKER_NAMES, COLOURS, kabsch, visible
from sims.medical_session import MedicalSession, serve


def numbers(values):
    return " ".join(str(float(x)) for x in values)


def configure(description=None):
    live.configure("clinic", description)
    live.TITLE = "FrameSafe · Medical theatre · tracked instrument and robot assistance"
    live.VIEW = dict(lookat=(.55, .25, 1.10), distance=4.2, azimuth=115., elevation=-20.)
    live.REFS["base_ref"] = live.T(p=(.15, -.35, .88))
    root = ET.fromstring(live.XML)
    ET.SubElement(root.find("asset"),"texture",name="theatre_sky",type="skybox",builtin="gradient",
                  rgb1=".18 .25 .32",rgb2=".07 .12 .20",width="512",height="3072")
    world = root.find("worldbody")
    root.find("visual/global").set("offheight", "1080")
    # All furniture is actual MuJoCo geometry, so it participates in ray occlusion.
    def geom(kind, pos, size, rgba, **kwargs):
        return ET.SubElement(world, "geom", type=kind, pos=pos, size=size, rgba=rgba, **kwargs)
    geom("capsule", ".15 -.35 .62", ".012 .25", ".35 .43 .46 1")
    # Separate world-upright tripod from the downward-facing sensor housing.
    tracker = root.find(".//body[@name='tracker']")
    for child in list(tracker):
        tracker.remove(child)
    ET.SubElement(tracker, "geom", type="box", size=".20 .045 .04", rgba=".1 .14 .17 1")
    for x in (-.14, .14):
        ET.SubElement(tracker, "geom", type="cylinder", size=".025 .008", pos=f"{x} 0 .045", rgba=".4 .08 .09 1")
    eye = np.asarray(live.CAM_EYE)
    ET.SubElement(world, "geom", name="tracker_stand", type="capsule", fromto=numbers([*eye, eye[0], eye[1], .2]), size=".014", rgba=".35 .43 .46 1")
    for i, angle in enumerate((0, 2*np.pi/3, 4*np.pi/3)):
        ET.SubElement(world, "geom", name=f"tracker_leg_{i}", type="capsule", fromto=numbers([eye[0], eye[1], .35, eye[0]+.32*np.cos(angle), eye[1]+.32*np.sin(angle), .03]), size=".012", rgba=".35 .43 .46 1")
    geom("box", "0 1.65 1.4", "2.4 .04 1.4", ".67 .81 .82 1", group="1")
    geom("box", "-1.75 .1 1.4", ".04 1.55 1.4", ".80 .87 .88 1", group="1")
    # Sterile drape and padded operating-table extensions, clear of the probe workspace.
    geom("box", ".72 .0 .767", ".295 .415 .007", ".08 .48 .52 1")
    geom("box", ".72 .66 .74", ".30 .24 .025", ".08 .48 .52 1")
    geom("box", ".72 -.61 .74", ".30 .18 .025", ".08 .48 .52 1")
    geom("ellipsoid", ".72 .68 .79", ".18 .12 .035", ".66 .83 .83 1")
    # Anaesthesia trolley and monitor, cabinets, instrument tray and waste bin.
    geom("box", "1.25 1.12 .43", ".28 .20 .40", ".86 .90 .91 1")
    geom("box", "1.25 1.12 .86", ".31 .23 .025", ".34 .43 .46 1")
    geom("box", "1.25 1.12 1.12", ".23 .035 .17", ".08 .13 .16 1")
    geom("box", "1.25 1.08 1.12", ".20 .006 .14", ".04 .28 .30 1")
    for i in range(4):
        geom("box", f"1.25 1.07 {1.0+i*.06}", ".13 .006 .003", ".10 .95 .55 1")
    for x in (-1.3, -.75):
        geom("box", f"{x} 1.34 .52", ".25 .23 .5", ".89 .92 .91 1")
        for z in (.35, .65, .93):
            geom("box", f"{x} 1.10 {z}", ".08 .015 .008", ".35 .45 .48 1")
    geom("box", "-.65 .78 .79", ".28 .21 .015", ".55 .66 .69 1")
    geom("cylinder", "-.65 .78 .39", ".025 .39", ".55 .66 .69 1")
    geom("cylinder", "-.65 .78 .035", ".19 .025", ".25 .32 .34 1")
    for x in (-.8, -.7, -.6):
        geom("capsule", f"{x} .78 .815", ".007 .12", ".8 .83 .86 1", euler="90 0 0")
    geom("cylinder", "-1.15 .65 .22", ".14 .21", ".18 .50 .53 1")
    # Overhead surgical light with a ring of individual lenses.
    geom("capsule", ".55 .75 2.55", ".035 .45", ".82 .86 .87 1", euler="90 0 0")
    geom("capsule", ".55 .30 2.45", ".025 .10", ".82 .86 .87 1")
    geom("capsule", ".55 1.2 2.75", ".03 .2", ".82 .86 .87 1")
    geom("cylinder", ".55 .30 2.35", ".27 .035", ".90 .93 .94 1")
    for angle in np.linspace(0, 2*np.pi, 9, endpoint=False):
        geom("sphere", numbers((.55+.18*np.cos(angle), .30+.18*np.sin(angle), 2.31)), ".035", "1 .98 .84 1")
    for name in ("base_ref", "table_ref", "needle"):
        body = root.find(f".//body[@name='{name}']")
        for g in list(body.findall("geom")):
            if g.get("type") == "sphere":
                body.remove(g)
        if name == "base_ref":
            body.set("pos", numbers(live.REFS[name][:3, 3]))
    # Known patterns are expressed about each tracked object's origin (needle tip included).
    for name, offset, scale in (("needle", (0, 0, .25), 1.0),
                                ("base_ref", (0, 0, .10), 2.0),
                                ("table_ref", (0, 0, .16), 2.0),
                                ("end_effector", (.10, 0, .14), 1.0)):
        if name == "end_effector":
            body = next(b for b in root.iter("body") if b.find("site[@name='tcp']") is not None)
            offset = np.asarray(offset)+np.fromstring(body.find("site[@name='tcp']").get("pos"), sep=" ")
        else:
            body = root.find(f".//body[@name='{name}']")
        cluster = ET.SubElement(body, "body", name=f"{name}_cluster")
        for colour, point, rgba in zip(MARKER_NAMES, PATTERN*scale+offset, COLOURS):
            ET.SubElement(cluster, "site", name=f"{name}_{colour}", pos=numbers(point), size=".001")
            ET.SubElement(cluster, "geom", name=f"{name}_{colour}", type="sphere", pos=numbers(point),
                          size=".009", rgba=numbers(rgba), group="5", contype="0", conaffinity="0", mass="0")
            ET.SubElement(cluster, "geom", type="capsule", fromto=numbers([*offset, *point]),
                          size=".002", rgba=".3 .35 .38 1", mass="0")
        ET.SubElement(cluster, "geom", type="capsule", fromto=numbers([0, 0, 0, *offset]),
                      size=".003", rgba=".3 .35 .38 1", mass="0")
    # Separate physical occluders permit tool loss and loss of both references.
    for name in ("needle", "base_ref", "table_ref"):
        body = ET.SubElement(world, "body", name=f"block_{name}", mocap="true", pos="0 0 -4")
        ET.SubElement(body, "geom", type="sphere", size=".16", rgba=".25 .35 .42 1")
    # Command markers are overlays, not objects that should block optical measurements.
    for name in ("cmd_fs", "cmd_naive"):
        for g in root.find(f".//body[@name='{name}']").iter("geom"):
            g.set("group", "3")
    live.XML = ET.tostring(root, encoding="unicode")


class MedicalWorld(live.World):
    display_full_camera_pose = True

    def bind(self, model, data):
        self.model, self.data = model, data
        self.measurements = {}
        self.raw_markers = {}
        self.animate = False
        self.camera_axes = np.eye(3)
        self.probe_axes = np.eye(3)
        self.unit_multiplier = 1.

    def needle(self, t):
        return super().needle(t if self.animate else 0.)

    def frame(self, t):
        m, d = self.model, self.data
        latency = .25 if self.fault == "stale" else .01
        capture = t-latency
        poses = dict(self.refs_true, needle=self.needle(capture), tracker=self.cam_true)
        for name, pose in poses.items():
            index = m.body(name).mocapid[0]
            d.mocap_pos[index] = pose[:3, 3]
            d.mocap_quat[index] = live.mat2quat(pose[:3, :3])
        mujoco.mj_forward(m, d)
        eye = self.cam_true[:3, 3]
        for name in ("needle", "base_ref", "table_ref"):
            hidden = (name == "needle" and self.fault == "occlusion") or (name != "needle" and self.fault == "camera_bump_hidden")
            centre = np.mean([d.site(f"{name}_{c}").xpos for c in MARKER_NAMES], axis=0)
            d.mocap_pos[m.body(f"block_{name}").mocapid[0]] = (eye+centre)/2 if hidden else (0, 0, -4)
        mujoco.mj_forward(m, d)
        results = {}
        reference_camera, reference_world, reference_sets = [], [], []
        for name in ("needle", "base_ref", "table_ref", "end_effector"):
            sites = [m.site(f"{name}_{c}").id for c in MARKER_NAMES]
            geoms = [m.geom(f"{name}_{c}").id for c in MARKER_NAMES]
            lens = eye+self.cam_true[:3, 2]*.06
            mask = np.array([visible(m, d, lens, d.site_xpos[s], g, m.body("tracker").id)
                             for s, g in zip(sites, geoms)])
            points = (d.site_xpos[sites]-eye) @ self.cam_true[:3, :3]
            points += self.rng.normal(0, .0002, points.shape)
            points = points@self.camera_axes.T
            if name in ("needle", "end_effector"):
                points = points@self.probe_axes.T
            points *= self.unit_multiplier
            self.raw_markers[name] = (mask, points.copy(), d.site_xpos[sites].copy())
            pose, rms = None, None
            if mask.sum() >= 3:
                pattern = m.site_pos[sites].copy()
                if name == "end_effector":
                    pattern -= m.site("tcp").pos
                rotation, translation, rms = kabsch(pattern[mask], points[mask])
                pose = live.T(rotation, translation*1000.)
                if name in self.refs_true:
                    reference_camera.extend(points[mask])
                    expected = live.REFS[name]
                    known = m.site_pos[sites][mask] @ expected[:3, :3].T+expected[:3, 3]
                    reference_world.extend(known)
                    reference_sets.append((points[mask], known))
            results[name] = pose
            self.measurements[name] = dict(visible=int(mask.sum()), tracked=pose is not None,
                                           rms_mm=None if rms is None else float(rms*1000),
                                           position_camera_mm=None if pose is None else pose[:3, 3].tolist(),
                                           quaternion_wxyz=None if pose is None else live.mat2quat(pose[:3, :3]).tolist())
        frame = dict(t_capture=capture, t_receive=t, needle=results["needle"],
                     refs={k: results[k] for k in self.refs_true})
        if all(results[k] is not None for k in self.refs_true):
            # Check independent inter-array bead distances before accepting a joint fit.
            # This avoids amplifying tiny orientation noise over the reference baseline.
            (a, expected_a), (b, expected_b) = reference_sets
            measured = np.linalg.norm(a[:, None]-b[None, :], axis=-1)
            expected = np.linalg.norm(expected_a[:, None]-expected_b[None, :], axis=-1)
            frame["reference_distance_error_m"] = float(np.max(np.abs(measured-expected)))
            rotation, translation, _ = kabsch(reference_camera, reference_world)
            frame["camera_candidate"] = live.T(rotation, translation)
        return frame


class MedicalApp(live.App):
    def __init__(self, *args):
        super().__init__(*args)
        self.world = MedicalWorld()
        self.world.bind(self.m, self.d)
        self.velocity = np.zeros(self.m.nv)
        self.render_option = mujoco.MjvOption()
        self.render_option.geomgroup[5] = 1
        self.session = MedicalSession(self)

    def ik(self, target, **kwargs):
        dt = kwargs.pop("dt", 1/self.fps)
        previous = self.d.qpos.copy()
        super().ik(target, **kwargs)
        desired = np.clip((self.d.qpos-previous)/dt, -np.radians(8), np.radians(8))
        self.velocity += np.clip(desired-self.velocity, -np.radians(15)*dt, np.radians(15)*dt)
        self.d.qpos[:] = previous+self.velocity*dt

    def loop(self):
        from PIL import Image
        import io
        self.r = mujoco.Renderer(self.m, self.wh[1], self.wh[0])
        previous = time.monotonic()
        try:
            while True:
                start = time.monotonic()
                elapsed = min(.5, max(1/60, start-previous))
                previous = start
                with self.lock:
                    # Sensor samples remain 60 Hz in simulation time, independent of rendering.
                    for _ in range(max(1, int(round(elapsed*60)))):
                        self.session.step(1/60)
                    self.r.update_scene(self.d, camera=self.cam, scene_option=self.render_option)
                    self.session.draw_frames(self.r.scene)
                    image = Image.fromarray(self.r.render())
                    output = io.BytesIO()
                    image.save(output, "JPEG", quality=85)
                    self.jpeg = output.getvalue()
                time.sleep(max(0., 1/self.fps-(time.monotonic()-start)))
        finally:
            self.r.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tm-description")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8084)
    parser.add_argument("--width", type=int, default=1100)
    parser.add_argument("--height", type=int, default=760)
    args = parser.parse_args()
    configure(args.tm_description)
    app = MedicalApp(args.width, args.height, 20)
    threading.Thread(target=app.loop, daemon=True).start()
    print(f"Medical theatre: http://{args.host}:{args.port}/", flush=True)
    serve(app, args.host, args.port)


if __name__ == "__main__":
    main()
