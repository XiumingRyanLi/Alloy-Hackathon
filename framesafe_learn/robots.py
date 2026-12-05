"""Robots the probe policy can calibrate: procedural arms and the team's Menagerie scenes.

Every robot is reduced to the same interface (`Rig`): arm joints, four tool beads,
an external tracking camera body and optional movable occluders. The policy only
ever sees robot-agnostic features, so it can be trained on one set of robots and
evaluated on robots it never saw.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from framesafe_sim.tracker import MARKER_NAMES, PATTERN

N_OCCLUDERS = 2
PARK = np.array((0.0, 0.0, -50.0))  # Occluders not in use sit far below the floor.


@dataclass
class Rig:
    name: str
    family: str
    model: mujoco.MjModel
    data: mujoco.MjData
    qpos_adr: np.ndarray       # qpos address per arm joint
    dof_adr: np.ndarray        # dof address per arm joint
    ranges: np.ndarray         # (n, 2) joint limits
    home: np.ndarray           # full qpos at home
    bead_sites: list[int]
    bead_geoms: list[int]
    camera_body: int
    camera_exclude: int        # body whose geoms rays may start inside (camera housing)
    workspace_centre: np.ndarray
    camera_nominal: np.ndarray  # nominal camera position, jittered per episode
    occluders: list[int] = field(default_factory=list)

    @property
    def dof(self) -> int:
        return len(self.qpos_adr)


def _bead_xml(prefix="optical") -> str:
    out = []
    for c, p in zip(MARKER_NAMES, PATTERN):
        x, y, z = p
        out.append(f'<site name="{prefix}_marker_{c}" pos="{x} {y} {z}" size="0.004"/>'
                   f'<geom name="{prefix}_bead_{c}" type="sphere" size="0.009" pos="{x} {y} {z}" '
                   f'contype="0" conaffinity="0" group="5" rgba="1 1 1 1"/>')
    return "".join(out)


def chain_xml(dof: int, rng: np.random.Generator) -> str:
    """A random serial arm: base yaw, then pitch/roll joints with random link lengths."""
    axes = ["0 0 1"] + [("0 1 0" if i % 3 != 2 else "1 0 0") for i in range(dof - 1)]
    lengths = rng.uniform(0.14, 0.32, dof)
    lengths *= rng.uniform(0.75, 1.05) / lengths.sum()  # total reach 0.75–1.05 m
    body, close = "", ""
    for i, (axis, length) in enumerate(zip(axes, lengths)):
        pos = "0 0 0.12" if i == 0 else f"0 0 {lengths[i-1]:.4f}"
        body += (f'<body name="link{i}" pos="{pos}">'
                 f'<joint name="j{i}" type="hinge" axis="{axis}" range="-2.6 2.6" limited="true"/>'
                 f'<geom type="capsule" fromto="0 0 0 0 0 {length:.4f}" size="0.035" rgba=".6 .65 .7 1"/>')
        close += "</body>"
    tool = (f'<body name="optical_marker_cluster" pos="0 0 {lengths[-1] + 0.06:.4f}">'
            f'<site name="gripperframe" pos="0 0 0" size="0.006"/>{_bead_xml()}</body>')
    occluders = "".join(
        f'<body name="occluder{k}" mocap="true" pos="{PARK[0]} {PARK[1]} {PARK[2]}">'
        f'<geom name="occluder_geom{k}" type="box" size="0.06 0.06 0.35" rgba=".9 .4 .1 .7"/></body>'
        for k in range(N_OCCLUDERS))
    return f"""<mujoco model="chain{dof}">
  <compiler angle="radian"/>
  <worldbody>
    <light pos="0 0 3"/>
    <geom name="floor" type="plane" size="4 4 0.1" rgba=".3 .3 .3 1"/>
    <body name="tracking_camera" pos="1.6 -1.2 1.6"><site name="lens" size="0.01"/></body>
    {occluders}
    {body}{tool}{close}
  </worldbody>
</mujoco>"""


def _rig_from_model(name, family, model, joint_ids, camera_body, camera_exclude, home_qpos,
                    workspace_centre, occluders=()):
    data = mujoco.MjData(model)
    data.qpos[:] = home_qpos
    mujoco.mj_fwdPosition(model, data)
    sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"optical_marker_{c}") for c in MARKER_NAMES]
    geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"optical_bead_{c}") for c in MARKER_NAMES]
    if min(sites + geoms) < 0:
        raise ValueError(f"{name}: missing optical tool beads")
    return Rig(name=name, family=family, model=model, data=data,
               qpos_adr=np.array([model.jnt_qposadr[j] for j in joint_ids]),
               dof_adr=np.array([model.jnt_dofadr[j] for j in joint_ids]),
               ranges=np.array([model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi)
                                for j in joint_ids], dtype=float),
               home=data.qpos.copy(), bead_sites=sites, bead_geoms=geoms,
               camera_body=camera_body, camera_exclude=camera_exclude,
               workspace_centre=np.asarray(workspace_centre, float),
               camera_nominal=model.body_pos[camera_body].copy(), occluders=list(occluders))


def chain_rig(dof: int, seed: int) -> Rig:
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(chain_xml(dof, rng))
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j{i}") for i in range(dof)]
    home = np.zeros(model.nq)
    # A bent, forward-reaching home pose so the tool starts in front of the base.
    for i, j in enumerate(joints):
        home[model.jnt_qposadr[j]] = 0.0 if i == 0 else rng.uniform(0.25, 0.7) * (1 if i == 1 else rng.choice((-1, 1)))
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tracking_camera")
    occluders = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"occluder{k}") for k in range(N_OCCLUDERS)]
    data = mujoco.MjData(model)
    data.qpos[:] = home
    mujoco.mj_fwdPosition(model, data)
    tool = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")].copy()
    return _rig_from_model(f"chain{dof}-{seed}", f"chain{dof}", model, joints, camera, -1, home, tool,
                           occluders)


MENAGERIE_SETUPS = {"tidybot": "tidybot_corner", "panda": "panda_corner", "ur5e": "ur5e_high"}


def menagerie_rig(robot: str) -> Rig:
    """The team's theatre scene for a Menagerie robot (needs FRAMESAFE_MENAGERIE)."""
    from framesafe_sim.preflight import build_scene  # Lazy: pulls in the team's scene composer.

    model, data = build_scene(MENAGERIE_SETUPS[robot])
    arm = [i for i in range(model.nu)
           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "").startswith("joint_")
           and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "")[6:].isdigit()]
    if not arm:  # Same rule as CalibrationDemo: hinge-joint actuators.
        arm = [i for i in range(model.nu) if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
               and model.jnt_type[model.actuator_trnid[i, 0]] == mujoco.mjtJoint.mjJNT_HINGE]
    joints = [int(model.actuator_trnid[i, 0]) for i in arm]
    joints = [j for j in joints if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE][:7]
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tracking_camera")
    housing = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "d435i")
    tool = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")].copy()
    return _rig_from_model(robot, robot, model, joints, camera, housing, data.qpos.copy(), tool)
