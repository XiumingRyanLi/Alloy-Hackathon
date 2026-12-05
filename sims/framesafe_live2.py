"""FrameSafe live MuJoCo demo: Omron TM5-900 mobile manipulator + optical tracker + tracked tool.

--env mine|clinic. Real robot via --tm-description PATH to Techman's tm_description
(BSD-3, (c) Techman Robot Inc.). The mine is procedural, not a real site. The mobile base is
approximate (not Omron's model).

Streams the rendered scene as MJPEG on http://<host>:<port>/ with buttons to inject faults live.
  MUJOCO_GL=egl python framesafe_live.py --port 8080        (GPU box; use osmesa without GPU)

LABELS (research demo, simulated data, no clinical use):
- Robot: Omron TM-style 6-axis arm on a mobile base, APPROXIMATE geometry (TM5-900-like link lengths),
  not the manufacturer's model. Kinematic only (joint positions set by IK, no dynamics).
- Tracker: SIMULATED Polaris-style optical tracker (mm, wxyz, 60 Hz, 0.25 mm noise).
- Gate: compact port of framesafe.monitor rules (units, latency, visibility, two-reference
  calibration verification, jump detection, settle). The full package lives in framesafe/.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import xml.etree.ElementTree as ET
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

# ---------------------------------------------------------------- geometry helpers


def rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def T(R=None, p=(0, 0, 0)):
    m = np.eye(4)
    if R is not None:
        m[:3, :3] = R
    m[:3, 3] = p
    return m


def inv(m):
    r = np.eye(4)
    r[:3, :3] = m[:3, :3].T
    r[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return r


def look_at(eye, target):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)  # camera looks along +z
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return T(np.column_stack([x, y, z]), eye)


def rot_angle_deg(a, b):
    R = a[:3, :3].T @ b[:3, :3]
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


# ---------------------------------------------------------------- scene

CAM_EYE, CAM_TARGET = (1.55, -1.05, 1.65), (0.62, 0.0, 0.8)
T_ROBOT_CAMERA = look_at(CAM_EYE, CAM_TARGET)
REFS = {
    "base_ref": T(rot_z(0), (0.22, 0.20, 0.36)),  # on the mobile base top plate
    "table_ref": T(rot_z(30), (0.88, -0.32, 0.76)),  # on the table corner
}
WORKSPACE = (np.array([0.40, -0.35, 0.76]), np.array([0.95, 0.35, 1.10]))
APPROX_ARM = """      <!-- TM5-900-like arm, approximate -->
      <body name="l0" pos=".1 0 .37">
        <geom type="cylinder" size=".075 .05" pos="0 0 .05" material="white"/>
        <body name="l1" pos="0 0 .145"><joint name="j1" axis="0 0 1" range="-270 270"/>
          <geom type="cylinder" size=".065 .07" material="white"/><geom type="cylinder" size=".067 .012" pos="0 0 .06" material="blue"/>
          <body name="l2" pos="0 0 0"><joint name="j2" axis="0 1 0" range="-180 180"/>
            <geom type="capsule" fromto="0 0 0 0 0 .429" size=".055" material="white"/>
            <geom type="cylinder" size=".068 .07" euler="90 0 0" material="white"/>
            <body name="l3" pos="0 0 .429"><joint name="j3" axis="0 1 0" range="-155 155"/>
              <geom type="cylinder" size=".058 .06" euler="90 0 0" material="white"/>
              <geom type="capsule" fromto="0 0 0 0 0 .411" size=".045" material="white"/>
              <body name="l4" pos="0 0 .411"><joint name="j4" axis="0 1 0" range="-180 180"/>
                <geom type="cylinder" size=".048 .05" euler="90 0 0" material="white"/>
                <geom type="cylinder" size=".05 .01" euler="90 0 0" pos="0 .045 0" material="blue"/>
                <body name="l5" pos="0 0 .106"><joint name="j5" axis="0 0 1" range="-180 180"/>
                  <geom type="cylinder" size=".045 .05" material="white"/>
                  <body name="l6" pos="0 0 .106"><joint name="j6" axis="0 1 0" range="-270 270"/>
                    <geom type="cylinder" size=".042 .04" euler="90 0 0" material="white"/>
                    <geom type="cylinder" size=".02 .04" pos="0 0 .07" material="grey"/>
                    <site name="tcp" pos="0 0 .113" size=".012" rgba="1 .5 0 1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
"""
APPROX_HOME = np.radians([0, 25, 95, -30, 0, 0])
ENV = "clinic"
TITLE = "FrameSafe · Omron-style MoMa + optical tracker + needle (MuJoCo, simulated)"
VIEW = dict(lookat=(0.85, -0.45, 0.95), distance=2.7, azimuth=215.0, elevation=-20)
Q_HOME = APPROX_HOME
REF_LABELS = {"base_ref": "base_ref", "table_ref": "table_ref"}


def clinic_tool(t):
    p = (0.68 + 0.09 * math.sin(2 * math.pi * 0.11 * t), 0.17 * math.sin(2 * math.pi * 0.07 * t),
         0.86 + 0.04 * math.sin(2 * math.pi * 0.13 * t + 1))
    return T(rot_z(25 * math.sin(0.3 * t)), p)


TOOL_PATH = clinic_tool
HOVER = np.array([0.0, 0.0, 0.12])  # robot tool point hovers 12 cm above the needle tip

CLINIC_XML = """
<mujoco model="framesafe_live">
  <option gravity="0 0 0"/>
  <visual><headlight ambient=".35 .35 .35" diffuse=".6 .6 .6"/><global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".86 .88 .9" rgb2=".8 .82 .85" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
    <material name="white" rgba=".93 .93 .92 1"/><material name="grey" rgba=".35 .37 .4 1"/>
    <material name="blue" rgba=".12 .35 .75 1"/><material name="dark" rgba=".08 .08 .09 1"/>
    <material name="marker" rgba=".95 .95 .95 1" specular="1" shininess="1"/>
  </asset>
  <worldbody>
    <light pos="0.5 -0.5 3" dir="0 0 -1" diffuse=".7 .7 .7" castshadow="true"/>
    <geom type="plane" size="4 4 .1" material="floor"/>
    <!-- mobile base (Omron LD-style, approximate) -->
    <body name="base" pos="0 0 0">
      <geom type="box" size=".32 .26 .16" pos="0 0 .19" material="grey"/>
      <geom type="box" size=".33 .27 .015" pos="0 0 .355" material="white"/>
      <geom type="cylinder" size=".07 .02" pos=" .22  .27 .07" euler="90 0 0" material="dark"/>
      <geom type="cylinder" size=".07 .02" pos=" .22 -.27 .07" euler="90 0 0" material="dark"/>
      <geom type="cylinder" size=".07 .02" pos="-.22  .27 .07" euler="90 0 0" material="dark"/>
      <geom type="cylinder" size=".07 .02" pos="-.22 -.27 .07" euler="90 0 0" material="dark"/>
      <geom name="lamp" type="sphere" size=".035" pos="-.25 0 .4" rgba=".1 .9 .1 1"/>
      ARM_PLACEHOLDER
    </body>
    <!-- table / phantom -->
    <geom type="box" size=".3 .42 .02" pos=".72 0 .74" material="white"/>
    <geom type="box" size=".02 .02 .36" pos=".46 .38 .36" material="grey"/><geom type="box" size=".02 .02 .36" pos=".98 .38 .36" material="grey"/>
    <geom type="box" size=".02 .02 .36" pos=".46 -.38 .36" material="grey"/><geom type="box" size=".02 .02 .36" pos=".98 -.38 .36" material="grey"/>
    <geom type="ellipsoid" size=".16 .1 .04" pos=".72 .05 .78" rgba=".95 .78 .68 1"/>
    <!-- fixed references -->
    <body name="base_ref" mocap="true" pos="BASEREF_POS">
      <geom type="box" size=".03 .03 .004" material="dark"/>
      <geom type="sphere" size=".008" pos=".025 .025 .01" material="marker"/><geom type="sphere" size=".008" pos="-.025 .025 .01" material="marker"/>
      <geom type="sphere" size=".008" pos=".025 -.025 .01" material="marker"/></body>
    <body name="table_ref" mocap="true" pos="TABLEREF_POS">
      <geom type="box" size=".03 .03 .004" material="dark"/>
      <geom type="sphere" size=".008" pos=".025 .025 .01" material="marker"/><geom type="sphere" size=".008" pos="-.025 .025 .01" material="marker"/>
      <geom type="sphere" size=".008" pos="-.025 -.025 .01" material="marker"/></body>
    <!-- needle tool (truth), tip at body origin -->
    <body name="needle" mocap="true" pos=".7 0 .86">
      <geom type="cylinder" fromto="0 0 0 0 0 .14" size=".0025" rgba=".8 .8 .85 1"/>
      <geom type="cylinder" fromto="0 0 .14 0 0 .24" size=".012" material="blue"/>
      <geom type="box" size=".05 .004 .004" pos="0 0 .25" material="dark"/>
      <geom type="sphere" size=".009" pos=".05 0 .25" material="marker"/><geom type="sphere" size=".009" pos="-.05 0 .25" material="marker"/>
      <geom type="sphere" size=".009" pos="0 0 .30" material="marker"/><geom type="cylinder" fromto="0 0 .25 0 0 .3" size=".003" material="dark"/>
    </body>
    <!-- optical tracker (Polaris-style) on tripod; moves when bumped -->
    <body name="tracker" mocap="true" pos="CAMEYE_POS">
      <geom type="box" size=".05 .3 .045" material="dark"/>
      <geom type="cylinder" size=".03 .01" pos=".05 .22 0" euler="0 90 0" rgba=".4 .1 .1 1"/>
      <geom type="cylinder" size=".03 .01" pos=".05 -.22 0" euler="0 90 0" rgba=".4 .1 .1 1"/>
      <geom type="cylinder" fromto="0 0 -.05 0 0 -1.65" size=".015" material="grey"/>
    </body>
    <!-- commands -->
    <body name="cmd_fs" mocap="true" pos="0 0 -1"><geom type="sphere" size=".018" rgba=".15 .4 1 .8" contype="0" conaffinity="0"/></body>
    <body name="cmd_naive" mocap="true" pos="0 0 -1"><geom type="sphere" size=".018" rgba="1 .15 .15 .7" contype="0" conaffinity="0"/></body>
  </worldbody>
</mujoco>"""

def fbm(shape, seed, octaves=6):
    rng = np.random.default_rng(seed)
    h, w = shape
    out = np.zeros(shape)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = 2 ** (o + 2)
        g = rng.random((n + 1, n + 1))
        ys, xs = np.linspace(0, n, h, endpoint=False), np.linspace(0, n, w, endpoint=False)
        y0, x0 = ys.astype(int), xs.astype(int)
        fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a, b = g[y0][:, x0], g[y0][:, x0 + 1]
        c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        tot += amp
        amp *= 0.5
    return out / tot


def rock_texture(path, seed=3, size=1024, tint=(0.62, 0.56, 0.5)):
    n = fbm((size, size), seed)
    fine = fbm((size, size), seed + 9, 7)
    v = 0.5 + 1.1 * (n - 0.5) + 0.35 * (fine - 0.5)
    img = np.clip(np.stack([v * t for t in tint], -1), 0, 1)
    Image.fromarray((img * 255).astype(np.uint8)).save(path)


def tunnel_obj(path, x0=-7.0, x1=0.95, half_w=2.2, wall_h=2.4, arch_h=1.5, seed=5):
    """Arched drift along +x ending in a rough face at x1. UV in metres/2."""
    rng = np.random.default_rng(seed)
    nx, nu = 90, 72

    def profile(u):
        L1, L2 = wall_h, math.pi * (half_w + arch_h) / 2
        tot = 2 * L1 + L2
        s = u * tot
        if s < L1:
            return -half_w, s
        if s < L1 + L2:
            a = math.pi * (s - L1) / L2
            return -half_w * math.cos(a), wall_h + arch_h * math.sin(a)
        return half_w, wall_h - (s - L1 - L2)
    noise = fbm((nx + 1, nu + 1), seed, 5) - 0.5
    verts, uvs, faces = [], [], []
    for i in range(nx + 1):
        x = x0 + (x1 - x0) * i / nx
        for j in range(nu + 1):
            y, z = profile(j / nu)
            d = 0.35 * noise[i, j] + 0.03 * rng.standard_normal()
            r = math.hypot(y, z - wall_h * 0.5) or 1
            verts.append((x, y + d * y / r, max(0.0, z + d * (z - wall_h * 0.5) / r)))
            uvs.append((x / 2, j * 9 / nu))
    for i in range(nx):
        for j in range(nu):
            a, b = i * (nu + 1) + j, (i + 1) * (nu + 1) + j
            faces += [(a, a + 1, b), (b, a + 1, b + 1)]
    base = len(verts)
    ny, nz = 50, 45
    fn = fbm((ny + 1, nz + 1), seed + 1, 6) - 0.5
    for j in range(ny + 1):
        for k in range(nz + 1):
            y = -half_w - 0.3 + (2 * half_w + 0.6) * j / ny
            z = (wall_h + arch_h + 0.4) * k / nz
            verts.append((x1 + 0.45 * fn[j, k] + 0.08, y, z))
            uvs.append((y / 2, z / 2))
    for j in range(ny):
        for k in range(nz):
            a, b = base + j * (nz + 1) + k, base + (j + 1) * (nz + 1) + k
            faces += [(a, b, a + 1), (b, b + 1, a + 1)]
    with open(path, "w") as f:
        for v in verts:
            f.write("v %.4f %.4f %.4f\n" % v)
        for t in uvs:
            f.write("vt %.4f %.4f\n" % t)
        for a, b, c in faces:  # both windings: visible from inside and out
            f.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n")
            f.write(f"f {a + 1}/{a + 1} {c + 1}/{c + 1} {b + 1}/{b + 1}\n")

    def face(y, z):  # bilinear, so the probe glides smoothly over the rock
        fy = min(max((y + half_w + 0.3) / (2 * half_w + 0.6) * ny, 0), ny - 1e-6)
        fz = min(max(z / (wall_h + arch_h + 0.4) * nz, 0), nz - 1e-6)
        j, k = int(fy), int(fz)
        a, b = fy - j, fz - k
        v = (fn[j, k] * (1 - a) * (1 - b) + fn[j + 1, k] * a * (1 - b) + fn[j, k + 1] * (1 - a) * b
             + fn[j + 1, k + 1] * a * b)
        return x1 + 0.08 + 0.45 * float(v)

    return face


def build(cache, x1=0.95):
    os.makedirs(cache, exist_ok=True)
    rock_texture(os.path.join(cache, "rock.png"), 3)
    rock_texture(os.path.join(cache, "gravel.png"), 11, 512, (0.45, 0.42, 0.39))
    return tunnel_obj(os.path.join(cache, "drift.obj"), x1=x1)


def tm_arm(desc, mount_pos):
    """Load Techman's TM5-900 URDF, return (asset xml, body xml, home qpos). Visual meshes only."""
    u = open(os.path.join(desc, "urdf", "tm5-900-nominal.urdf")).read()
    u = re.sub(r"<gazebo.*?</gazebo>", "", u, flags=re.S)
    u = re.sub(r"<transmission.*?</transmission>", "", u, flags=re.S)
    u = u.replace("package://tm_description/", os.path.abspath(desc).replace(os.sep, "/").rstrip("/") + "/")
    u = re.sub(r"(visual/[\w\-]+)\.obj", r"\1.stl", u)
    u = re.sub(r"(<robot[^>]*>)", r'\1<mujoco><compiler discardvisual="false" fusestatic="false" strippath="false"/></mujoco>', u, count=1)
    tmp = os.path.join(CACHE, "tm5.urdf")
    open(tmp, "w").write(u)
    m = mujoco.MjModel.from_xml_path(tmp)
    out = os.path.join(CACHE, "tm5.xml")
    mujoco.mj_saveLastXML(out, m)
    root = ET.parse(out).getroot()
    assets = [e for e in root.find("asset") if not e.get("name", "").endswith("_c")]
    link0 = root.find(".//body[@name='link_0']")
    colors = {"tm5-base": ".2 .21 .23 1", "tm5-900_arm1": ".94 .94 .93 1", "tm5-900_arm2": ".94 .94 .93 1",
              "tmr_400w_01": ".78 .8 .82 1", "tmr_100w_01": ".78 .8 .82 1", "tmr_100w_02": ".78 .8 .82 1",
              "tmr_ee": ".25 .27 .3 1"}
    for j in link0.iter("joint"):  # saved model is in radians; our scene compiles in degrees
        if j.get("range"):
            j.set("range", " ".join(f"{math.degrees(float(v)):.4f}" for v in j.get("range").split()))
    for body in link0.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("mesh", "").endswith("_c"):
                body.remove(g)
            else:
                g.set("rgba", colors.get(g.get("mesh"), ".8 .8 .8 1"))
                g.set("material", "metal")
                g.attrib.pop("group", None)
        if body.get("name") == "link_6":
            ET.SubElement(body, "geom", type="cylinder", size=".018 .06", pos="0 0 .06", rgba=".95 .55 .05 1")
            ET.SubElement(body, "site", name="tcp", pos="0 0 .13", size=".01", rgba="1 .5 0 1")
    link0.set("pos", mount_pos)
    asset_xml = "".join(ET.tostring(a, encoding="unicode") for a in assets)
    return asset_xml, ET.tostring(link0, encoding="unicode"), np.radians([0, -20, 100, -80, 90, 0])


MINE_XML = """
<mujoco model="framesafe_mine">
  <option gravity="0 0 0"/>
  <visual><headlight ambient=".22 .21 .2" diffuse=".3 .29 .27" specular="0 0 0"/>
    <global offwidth="1920" offheight="1080"/><quality shadowsize="8192" offsamples="8"/>
    <map fogstart="5" fogend="16" haze=".4" shadowclip="6"/><rgba fog=".09 .085 .08 1" haze=".18 .16 .14 1"/></visual>
  <asset>
    <texture name="rock" type="2d" file="CACHE/rock.png"/>
    <texture name="gravel" type="2d" file="CACHE/gravel.png"/>
    <material name="rock" texture="rock" texrepeat="1 1" specular=".15" shininess=".1" reflectance="0"/>
    <material name="gravel" texture="gravel" texrepeat="6 6" specular=".05"/>
    <mesh name="drift" file="CACHE/drift.obj"/>
    <material name="white" rgba=".93 .93 .92 1" specular=".4"/><material name="grey" rgba=".3 .32 .35 1"/>
    <material name="blue" rgba=".12 .35 .75 1"/><material name="dark" rgba=".08 .08 .09 1"/>
    <material name="metal" specular=".6" shininess=".7"/>
    <material name="hiviz" rgba=".95 .55 .05 1" specular=".3"/><material name="duct" rgba=".85 .7 .1 1" specular=".2"/>
    <material name="marker" rgba=".97 .97 .97 1" specular="1" shininess="1" emission=".3"/>
    ARM_ASSETS
  </asset>
  <worldbody>
    <geom type="mesh" mesh="drift" material="rock" contype="0" conaffinity="0"/>
    <geom type="plane" size="12 3 .1" pos="-3 0 0.005" material="gravel"/>
    <light name="lamp1" pos="-1.5 0 3.6" dir="0 0 -1" diffuse=".9 .75 .55" attenuation=".2 .1 .02" castshadow="false"/>
    <light name="lamp2" pos="-5 0 3.6" dir="0 0 -1" diffuse=".8 .68 .5" attenuation=".2 .1 .02" castshadow="false"/>
    <geom type="capsule" fromto="-1.7 0 3.75 -1.3 0 3.75" size=".04" rgba="1 .9 .7 1" material="marker"/>
    <geom type="capsule" fromto="-5.2 0 3.75 -4.8 0 3.75" size=".04" rgba="1 .9 .7 1" material="marker"/>
    <geom type="cylinder" fromto="-7 1.2 3.35 0.2 1.2 3.35" size=".32" material="duct"/>
    <geom type="capsule" fromto="-7 -2.0 1.9 0.4 -2.0 1.9" size=".02" material="dark"/>
    <geom type="capsule" fromto="-7 -2.0 1.75 0.4 -2.0 1.75" size=".015" rgba=".7 .15 .1 1"/>
    BOLTS
    <geom type="box" size="4 .04 .03" pos="-3.5 -.55 .03" material="grey"/><geom type="box" size="4 .04 .03" pos="-3.5 .55 .03" material="grey"/>
    <body name="base" pos="0 0 0">
      <geom type="box" size=".32 .26 .16" pos="0 0 .19" material="grey"/>
      <geom type="box" size=".33 .27 .015" pos="0 0 .355" material="hiviz"/>
      <geom type="cylinder" size=".09 .03" pos=" .22  .28 .09" euler="90 0 0" material="dark"/>
      <geom type="cylinder" size=".09 .03" pos=" .22 -.28 .09" euler="90 0 0" material="dark"/>
      <geom type="cylinder" size=".09 .03" pos="-.22  .28 .09" euler="90 0 0" material="dark"/>
      <geom type="cylinder" size=".09 .03" pos="-.22 -.28 .09" euler="90 0 0" material="dark"/>
      <geom type="box" size=".02 .2 .03" pos=".33 0 .3" rgba="1 .95 .85 1" material="marker"/>
      <light name="head1" mode="fixed" pos=".35 .15 .32" dir="1 0 .25" cutoff="40" exponent="4" diffuse="1.6 1.55 1.45" attenuation="1 0 0" castshadow="true"/>
      <light name="head2" mode="fixed" pos=".35 -.15 .32" dir="1 0 .35" cutoff="40" exponent="4" diffuse="1.3 1.25 1.15" attenuation="1 0 0" castshadow="false"/>
      <geom name="lamp" type="sphere" size=".035" pos="-.25 0 .4" rgba=".1 .9 .1 1" material="marker"/>
      ARM_PLACEHOLDER
    </body>
    <body name="base_ref" mocap="true" pos="BASEREF_POS">
      <geom type="box" size=".03 .03 .004" material="dark"/>
      <geom type="sphere" size=".008" pos=".025 .025 .01" material="marker"/><geom type="sphere" size=".008" pos="-.025 .025 .01" material="marker"/>
      <geom type="sphere" size=".008" pos=".025 -.025 .01" material="marker"/></body>
    <body name="table_ref" mocap="true" pos="TABLEREF_POS">
      <geom type="cylinder" size=".06 .01" euler="90 0 0" material="grey"/>
      <geom type="box" size=".03 .006 .03" pos="0 -.012 0" material="dark"/>
      <geom type="sphere" size=".008" pos=".025 -.02 .025" material="marker"/><geom type="sphere" size=".008" pos="-.025 -.02 .025" material="marker"/>
      <geom type="sphere" size=".008" pos="-.025 -.02 -.025" material="marker"/></body>
    <body name="needle" mocap="true" pos=".8 0 .9">
      <geom type="cylinder" fromto="0 0 0 0 0 .16" size=".004" rgba=".75 .75 .78 1" material="metal"/>
      <geom type="cylinder" fromto="0 0 .16 0 0 .3" size=".016" material="hiviz"/>
      <geom type="box" size=".05 .004 .004" pos="0 0 .31" material="dark"/>
      <geom type="sphere" size=".009" pos=".05 0 .31" material="marker"/><geom type="sphere" size=".009" pos="-.05 0 .31" material="marker"/>
      <geom type="sphere" size=".009" pos="0 0 .36" material="marker"/><geom type="cylinder" fromto="0 0 .31 0 0 .36" size=".003" material="dark"/>
    </body>
    <body name="tracker" mocap="true" pos="CAMEYE_POS">
      <geom type="box" size=".05 .3 .045" material="dark"/>
      <geom type="cylinder" size=".03 .01" pos=".05 .22 0" euler="0 90 0" rgba=".5 .1 .1 1" material="marker"/>
      <geom type="cylinder" size=".03 .01" pos=".05 -.22 0" euler="0 90 0" rgba=".5 .1 .1 1" material="marker"/>
      <geom type="cylinder" fromto="0 0 -.05 -.25 .25 -1.7" size=".012" material="grey"/>
      <geom type="cylinder" fromto="0 0 -.05 -.25 -.25 -1.7" size=".012" material="grey"/>
      <geom type="cylinder" fromto="0 0 -.05 .3 0 -1.7" size=".012" material="grey"/>
    </body>
    <body name="cmd_fs" mocap="true" pos="0 0 -1"><geom type="sphere" size=".02" rgba=".15 .45 1 .85" material="marker" contype="0" conaffinity="0"/></body>
    <body name="cmd_naive" mocap="true" pos="0 0 -1"><geom type="sphere" size=".02" rgba="1 .15 .15 .75" material="marker" contype="0" conaffinity="0"/></body>
  </worldbody>
</mujoco>"""

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
XML = ""


def configure(env, tm_desc):
    global ENV, XML, CAM_EYE, CAM_TARGET, T_ROBOT_CAMERA, REFS, WORKSPACE, HOVER, TOOL_PATH, VIEW, TITLE, Q_HOME, REF_LABELS
    os.makedirs(CACHE, exist_ok=True)
    ENV = env
    if env == "mine":
        face = build(CACHE, x1=0.55)
        CAM_EYE, CAM_TARGET = (-1.3, -1.45, 1.75), (0.75, 0.05, 0.9)
        REFS = {"base_ref": T(rot_z(0), (0.22, 0.20, 0.36)),
                "table_ref": T(rot_z(0), (-0.2, 1.95, 1.35))}  # rock-bolt plate on the rib wall
        REF_LABELS = {"base_ref": "base_ref", "table_ref": "rib-bolt ref"}
        WORKSPACE = (np.array([0.35, -0.7, 0.35]), np.array([1.2, 0.7, 1.5]))
        HOVER = np.array([-0.16, 0.0, 0.14])

        def mine_tool(t):
            y = 0.32 * math.sin(2 * math.pi * 0.06 * t)
            z = 0.95 + 0.25 * math.sin(2 * math.pi * 0.09 * t + 0.7)
            x = face(y, z) - 0.01
            zax = np.array([-0.8, 0.0, -0.6])  # probe axis: from tip back toward the operator and down
            xax = np.array([0.0, 1.0, 0.0])
            yax = np.cross(zax, xax)
            return T(np.column_stack([xax, yax, zax]), (x, y, z))

        TOOL_PATH = mine_tool
        VIEW = dict(lookat=(0.45, 0.0, 1.0), distance=1.95, azimuth=72.0, elevation=-8)
        TITLE = "FrameSafe · Omron TM5-900 MoMa surveying a mine face · optical tracker + probe (MuJoCo, simulated)"
        bolts = "".join(
            f'<geom type="cylinder" size=".05 .008" pos="{x} {side * 2.05} {z}" euler="90 0 0" material="grey"/>'
            for x in (-6, -4.5, -3, -1.5) for side in (-1, 1) for z in (1.2, 2.2))
        base = MINE_XML.replace("BOLTS", bolts).replace("CACHE", CACHE.replace(os.sep, "/"))
    else:
        CAM_EYE, CAM_TARGET = (1.55, -1.05, 1.65), (0.62, 0.0, 0.8)
        REFS = {"base_ref": T(rot_z(0), (0.22, 0.20, 0.36)), "table_ref": T(rot_z(30), (0.88, -0.32, 0.76))}
        WORKSPACE = (np.array([0.40, -0.35, 0.76]), np.array([0.95, 0.35, 1.10]))
        HOVER = np.array([0.0, 0.0, 0.12])
        TOOL_PATH = clinic_tool
        base = CLINIC_XML
        if tm_desc:
            base = base.replace("<asset>", '<asset><material name="metal" specular=".6" shininess=".7"/>ARM_ASSETS', 1)
    T_ROBOT_CAMERA = look_at(CAM_EYE, CAM_TARGET)
    if tm_desc:
        assets, arm, Q_HOME = tm_arm(tm_desc, ".1 0 .37")
        TITLE = TITLE.replace("Omron-style MoMa", "Omron TM5-900 MoMa")
    else:
        assets, arm, Q_HOME = "", APPROX_ARM, APPROX_HOME
    XML = (base.replace("ARM_ASSETS", assets).replace("ARM_PLACEHOLDER", arm)
           .replace("BASEREF_POS", " ".join(map(str, REFS["base_ref"][:3, 3])))
           .replace("TABLEREF_POS", " ".join(map(str, REFS["table_ref"][:3, 3])))
           .replace("CAMEYE_POS", " ".join(map(str, CAM_EYE))))


# ---------------------------------------------------------------- simulated tracker + gate

FAULTS = {
    "none": "Nominal",
    "unit_mismatch": "Fault 1: mm read as m",
    "stale": "Fault 2: 250 ms latency",
    "occlusion": "Fault 3: needle occluded",
    "camera_bump": "Fault 4: camera bumped, refs visible",
    "camera_bump_hidden": "Fault 5a: camera bumped, refs hidden",
    "ref_displaced": "Fault 5b: secondary reference knocked",
}
BUMP = T(rot_z(2.0), (0.04, -0.03, 0.01))


class World:
    def __init__(self):
        self.fault = "none"
        self.cam_true = T_ROBOT_CAMERA.copy()
        self.refs_true = {k: v.copy() for k, v in REFS.items()}
        self.rng = np.random.default_rng(7)
        self.t = 0.0

    def set_fault(self, name):
        self.fault = name
        self.cam_true = T_ROBOT_CAMERA @ BUMP if name in ("camera_bump", "camera_bump_hidden") else T_ROBOT_CAMERA.copy()
        self.refs_true = {k: v.copy() for k, v in REFS.items()}
        if name == "ref_displaced":
            self.refs_true["table_ref"][:3, 3] += [0.025, -0.004, 0]

    def needle(self, t):
        return TOOL_PATH(t)

    def frame(self, t):
        lat = 0.25 if self.fault == "stale" else 0.008 + self.rng.uniform(0, 0.004)
        tc = t - lat

        def obs(Tx, visible=True):
            if not visible:
                return None
            o = inv(self.cam_true) @ Tx
            o = o.copy()
            o[:3, 3] = (o[:3, 3] + self.rng.normal(0, 0.00025, 3)) * 1000.0  # device streams mm
            return o

        refs_vis = self.fault != "camera_bump_hidden"
        return {
            "t_capture": tc, "t_receive": t,
            "needle": obs(self.needle(tc), self.fault != "occlusion"),
            "refs": {k: obs(v, refs_vis) for k, v in self.refs_true.items()},
        }


class Gate:
    """Compact port of framesafe.monitor. Fail closed."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.units = 0.001  # contract: mm
        self.cal = T_ROBOT_CAMERA.copy()
        self.cal_ver = "cal-001"
        self.reloc = 0
        self.latched = None
        self.last_verified = None
        self.cand, self.cand_n = None, 0
        self.streak = 0
        self.last_tool = None
        self.verify_after = -1.0

    def norm(self, o):
        m = o.copy()
        m[:3, 3] = m[:3, 3] * self.units
        return m

    def step(self, f):
        t = f["t_receive"]
        if self.latched:
            return self._out(self.latched[0], [self.latched[1]], self.latched[2])
        if t - f["t_capture"] > 0.05:
            return self._out("HOLD", ["STALE"], f"sample {1000 * (t - f['t_capture']):.0f} ms old (budget 50 ms)")
        seen = {k: self.norm(v) for k, v in f["refs"].items() if v is not None}
        for k, o in seen.items():
            exp = np.linalg.norm((inv(self.cal) @ REFS[k])[:3, 3])
            ratio = np.linalg.norm(o[:3, 3]) / exp
            if abs(ratio - 1) > 0.05 and any(abs(ratio / r - 1) < 0.05 for r in (1000, 0.001, 100, 10, 25.4)):
                self.latched = ("BLOCKED", "UNIT_MISMATCH",
                                f"'{k}' appears {ratio:.0f}x further than contract allows: mm read as m")
                return self._out(*[self.latched[0], [self.latched[1]], self.latched[2]])
        if len(seen) == 2:
            rel_exp = inv(REFS["base_ref"]) @ REFS["table_ref"]
            rel_obs = inv(seen["base_ref"]) @ seen["table_ref"]
            dp = np.linalg.norm(rel_exp[:3, 3] - rel_obs[:3, 3])
            dp = f.get("reference_distance_error_m", dp)
            if dp > 0.003 or rot_angle_deg(rel_exp, rel_obs) > 1.0:
                self.latched = ("PAUSED", "REFERENCE_INCONSISTENT",
                                f"references disagree by {dp * 1000:.1f} mm: cannot verify camera, pausing")
                return self._out(self.latched[0], [self.latched[1]], self.latched[2])
        if seen:
            ok = all(np.linalg.norm((self.cal @ o)[:3, 3] - REFS[k][:3, 3]) < 0.003 for k, o in seen.items())
            if ok:
                self.last_verified, self.cand, self.cand_n = t, None, 0
            elif len(seen) < 2:
                return self._out("PAUSED", ["CALIBRATION_UNVERIFIED"], "only one reference: cannot prove camera pose")
            else:
                cand = f.get("camera_candidate")
                if cand is None:
                    cand = REFS["base_ref"] @ inv(seen["base_ref"])
                chk = np.linalg.norm((cand @ seen["table_ref"])[:3, 3] - REFS["table_ref"][:3, 3])
                if chk > 0.003:
                    return self._out("PAUSED", ["CALIBRATION_UNVERIFIED"], "re-solved transform fails check")
                if self.cand is None or np.linalg.norm(cand[:3, 3] - self.cand[:3, 3]) > 0.003:
                    self.cand, self.cand_n = cand, 1
                    shift = np.linalg.norm(cand[:3, 3] - self.cal[:3, 3]) * 1000
                    return self._out("REVALIDATING", ["CAMERA_MOVED"],
                                     f"camera moved {shift:.0f} mm; re-solved from base_ref, verified by {REF_LABELS['table_ref']} "
                                     f"({chk * 1000:.1f} mm)")
                self.cand_n += 1
                if self.cand_n < 10:
                    return self._out("REVALIDATING", ["CAMERA_MOVED"], f"candidate stable {self.cand_n}/10")
                self.reloc += 1
                self.cal, self.cal_ver, self.cand = self.cand, f"cal-001+reloc{self.reloc}", None
                self.last_verified, self.verify_after = t, -1.0
        if self.last_verified is None or t - self.last_verified > 0.5:
            return self._out("PAUSED", ["CALIBRATION_UNVERIFIED"], "references not seen for > 0.5 s: refusing to trust camera")
        if self.verify_after >= 0 and self.last_verified <= self.verify_after:
            return self._out("PAUSED", ["CALIBRATION_UNVERIFIED"], "needle jumped; waiting for references")
        if f["needle"] is None:
            self.last_tool = None
            return self._out("HOLD", ["OCCLUDED"], "needle not visible")
        tool = (self.cal @ self.norm(f["needle"]))[:3, 3]
        if self.last_tool is not None:
            v = np.linalg.norm(tool - self.last_tool[1]) / max(f["t_capture"] - self.last_tool[0], 1e-6)
            if v > 1.0:
                self.verify_after = t
                self.last_tool = (f["t_capture"], tool)
                return self._out("PAUSED", ["JUMP"], f"needle moved {v:.1f} m/s: possible camera bump")
        self.last_tool = (f["t_capture"], tool)
        if np.any(tool < WORKSPACE[0]) or np.any(tool > WORKSPACE[1]):
            return self._out("HOLD", ["OUT_OF_BOUNDS"], "target outside workspace")
        self.streak += 1
        if self.streak < 10:
            return {"state": "HOLD", "codes": ["SETTLING"], "detail": f"{self.streak}/10 good frames",
                    "cmd": None, "cal": self.cal_ver}
        return {"state": "RUN", "codes": [], "detail": "verified", "cmd": tool, "cal": self.cal_ver}

    def _out(self, state, codes, detail):
        self.streak = 0
        return {"state": state, "codes": codes, "detail": detail, "cmd": None, "cal": self.cal_ver}


# ---------------------------------------------------------------- app


class App:
    COLORS = {"RUN": (46, 157, 79), "HOLD": (224, 164, 0), "REVALIDATING": (59, 130, 196),
              "PAUSED": (210, 60, 60), "BLOCKED": (122, 31, 31)}

    def __init__(self, w, h, fps):
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.d = mujoco.MjData(self.m)
        self.r = None  # GL context must be created on the render thread (see loop)
        self.wh = (w, h)
        self.world, self.gate = World(), Gate()
        self.fps = fps
        self.lock = threading.Lock()
        self.jpeg = b""
        self.status = {}
        self.mid = {n: self.m.body(n).mocapid[0] for n in ("needle", "tracker", "cmd_fs", "cmd_naive", "base_ref", "table_ref")}
        self.site = self.m.site("tcp").id
        self.lamp = self.m.geom("lamp").id
        self.d.qpos[:] = Q_HOME
        self.target = None
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = VIEW["lookat"]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = VIEW["distance"], VIEW["azimuth"], VIEW["elevation"]
        self.unsafe = {"fs": 0, "naive": 0}
        try:
            self.font = ImageFont.load_default(size=22)
            self.small = ImageFont.load_default(size=16)
        except TypeError:
            self.font = self.small = ImageFont.load_default()

    def inject(self, name):
        with self.lock:
            if name == "reset":
                self.world.set_fault("none")
                self.gate.reset()
                self.unsafe = {"fs": 0, "naive": 0}
            elif name in FAULTS:
                self.world.set_fault(name)
                self.gate.units = 1.0 if name == "unit_mismatch" else 0.001

    def ik(self, target, iters=8, max_step=0.03):
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            err = target - self.d.site_xpos[self.site]
            if np.linalg.norm(err) < 1e-3:
                break
            jacp = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jacp, None, self.site)
            # posture bias keeps j5 near 0 and wrist pointing down-ish
            dq = jacp.T @ np.linalg.solve(jacp @ jacp.T + 0.01 * np.eye(3), err)
            dq += 0.02 * (Q_HOME - self.d.qpos) * np.array([0, 0, 0, 1, 1, 1])
            self.d.qpos[:] += np.clip(dq, -max_step, max_step)
            lim = self.m.jnt_limited.astype(bool)
            self.d.qpos[lim] = np.clip(self.d.qpos[lim], self.m.jnt_range[lim, 0], self.m.jnt_range[lim, 1])

    def loop(self):
        t0 = time.monotonic()
        sim_t = 0.0
        self.r = mujoco.Renderer(self.m, self.wh[1], self.wh[0])
        while True:
            frame_start = time.monotonic()
            with self.lock:
                for _ in range(2):  # 60 Hz tracker, 30 Hz render
                    sim_t += 1 / 60
                    f = self.world.frame(sim_t)
                    g = self.gate.step(f)
                    truth = self.world.needle(sim_t)[:3, 3]
                    naive = None
                    if f["needle"] is not None:
                        o = f["needle"].copy()
                        o[:3, 3] *= self.gate.units
                        naive = (T_ROBOT_CAMERA @ o)[:3, 3]
                    else:
                        naive = T_ROBOT_CAMERA[:3, 3]  # adapter zero pose = camera origin
                    if g["cmd"] is not None:
                        self.target = g["cmd"]
                        if np.linalg.norm(g["cmd"] - truth) > 0.01:
                            self.unsafe["fs"] += 1
                    if np.linalg.norm(naive - truth) > 0.01 or self.world.fault == "stale":
                        self.unsafe["naive"] += 1
                self.d.mocap_pos[self.mid["needle"]] = self.world.needle(sim_t)[:3, 3]
                self.d.mocap_quat[self.mid["needle"]] = mat2quat(self.world.needle(sim_t)[:3, :3])
                ct = self.world.cam_true
                self.d.mocap_pos[self.mid["tracker"]] = ct[:3, 3]
                yaw = math.degrees(math.atan2(ct[1, 2], ct[0, 2]))  # lenses (+x) face the viewing direction
                self.d.mocap_quat[self.mid["tracker"]] = mat2quat(rot_z(yaw))
                if getattr(self.world, "display_full_camera_pose", False):
                    self.d.mocap_quat[self.mid["tracker"]] = mat2quat(ct[:3, :3])
                self.d.mocap_pos[self.mid["table_ref"]] = self.world.refs_true["table_ref"][:3, 3]
                self.d.mocap_pos[self.mid["cmd_fs"]] = g["cmd"] if g["cmd"] is not None else (0, 0, -1)
                self.d.mocap_pos[self.mid["cmd_naive"]] = np.clip(naive, -3, 3)
                if self.target is not None and g["state"] == "RUN":
                    self.ik(self.target + HOVER)
                mujoco.mj_forward(self.m, self.d)
                self.m.geom_rgba[self.lamp][:3] = np.array(self.COLORS[g["state"]]) / 255
                self.r.update_scene(self.d, camera=self.cam, scene_option=getattr(self, "render_option", None))
                img = Image.fromarray(self.r.render())
                truth_err = None if g["cmd"] is None else np.linalg.norm(g["cmd"] - truth) * 1000
                self.status = {"t": round(sim_t, 2), "fault": self.world.fault, "state": g["state"], "codes": g["codes"],
                               "detail": g["detail"], "calibration": g["cal"], "unsafe": dict(self.unsafe),
                               "framesafe_err_mm": None if truth_err is None else round(truth_err, 1),
                               "naive_err_mm": round(float(np.linalg.norm(naive - truth) * 1000), 1)}
                self._overlay(img)
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=80)
                self.jpeg = buf.getvalue()
            time.sleep(max(0.0, 1 / self.fps - (time.monotonic() - frame_start)))
            _ = t0

    def _overlay(self, img):
        s = self.status
        dr = ImageDraw.Draw(img, "RGBA")
        col = self.COLORS[s["state"]]
        dr.rectangle([0, 0, img.width, 74], fill=(255, 255, 255, 215))
        dr.rectangle([14, 12, 200, 60], fill=col + (255,))
        dr.text((26, 22), s["state"], fill="white", font=self.font)
        dr.text((215, 12), f"{FAULTS[s['fault']]}   ·   {', '.join(s['codes']) or 'all checks pass'}", fill=(20, 20, 20), font=self.small)
        dr.text((215, 34), s["detail"][:110], fill=(70, 70, 70), font=self.small)
        fe = "--" if s["framesafe_err_mm"] is None else f"{s['framesafe_err_mm']:.1f} mm"
        dr.rectangle([0, img.height - 34, img.width, img.height], fill=(255, 255, 255, 215))
        dr.text((14, img.height - 28),
                f"blue = FrameSafe command ({fe})   red = naive integration ({s['naive_err_mm']:.0f} mm)   "
                f"unsafe frames: FrameSafe {s['unsafe']['fs']} / naive {s['unsafe']['naive']}   "
                f"calibration {s['calibration']}   SIMULATED tracker", fill=(30, 30, 30), font=self.small)


PAGE = """<!DOCTYPE html><html><head><meta charset=utf-8><title>FrameSafe live</title>
<style>body{font:15px system-ui;margin:0;background:#111;color:#eee;text-align:center}img{max-width:100%;margin-top:8px}
button{font:15px system-ui;margin:4px;padding:8px 12px;border-radius:8px;border:0;background:#2b2f36;color:#fff;cursor:pointer}
button:hover{background:#3b82c4}.r{background:#7a1f1f}</style></head><body>
<h2 style="margin:10px">TITLE</h2>
<img src="/stream"><div>BUTTONS<button class=r onclick="f('reset')">Reset / human review</button></div>
<script>function f(n){fetch('/fault?name='+n)}</script></body></html>"""


def serve(app, host, port):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                btn = "".join(f"<button onclick=\"f('{k}')\">{v}</button>" for k, v in FAULTS.items())
                body = PAGE.replace("BUTTONS", btn).replace("TITLE", TITLE).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/fault":
                app.inject(parse_qs(u.query).get("name", ["none"])[0])
                self.send_response(204)
                self.end_headers()
            elif u.path == "/state":
                body = json.dumps(app.status).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = app.jpeg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(1 / app.fps)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_response(404)
                self.end_headers()

    ThreadingHTTPServer((host, port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--env", choices=["mine", "clinic"], default="mine")
    ap.add_argument("--tm-description", help="path to Techman tm_description (real TM5-900 meshes)")
    ap.add_argument("--snapshot", help="render a few seconds per fault to PNGs in this folder and exit")
    a = ap.parse_args()
    configure(a.env, a.tm_description)
    app = App(a.width, a.height, a.fps)
    if a.snapshot:
        os.makedirs(a.snapshot, exist_ok=True)
        app.fps = 1e9
        th = threading.Thread(target=app.loop, daemon=True)
        th.start()
        for name in ["none", "camera_bump", "reset", "unit_mismatch", "reset", "ref_displaced"]:
            app.inject(name)
            time.sleep(2.5)
            open(os.path.join(a.snapshot, f"{name}.jpg"), "wb").write(app.jpeg)
            print(name, app.status)
        return
    threading.Thread(target=app.loop, daemon=True).start()
    print(f"FrameSafe live: http://{a.host}:{a.port}/  (open via the machine's NetBird IP)")
    serve(app, a.host, a.port)


if __name__ == "__main__":
    main()
