"""MuJoCo adapter: fixed Cartesian interface over different joint counts.

All motion here is kinematic simulation. It is not a physical robot driver.
An unknown robot needs an explicit tool/joint adapter, not a guessed motor map.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


@dataclass(frozen=True)
class RobotSpec:
    xml: str
    tool_body: str
    tool_offset: tuple[float, float, float]
    joints: tuple[str, ...]


def load_adapter(path):
    """A declared MJCF adapter is required before evaluating a new robot."""
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text())
    if config.get("sensor_mode") != "external_position3d":
        raise ValueError("Only external_position3d sensing is supported in this experiment")
    model_path = Path(config["xml"]).expanduser()
    if not model_path.is_absolute():
        model_path = path.parent/model_path
    offset = tuple(float(v) for v in config["tool_offset_m"])
    if len(offset) != 3 or not np.isfinite(offset).all() or not config["arm_joints"]:
        raise ValueError("Declare finite tool_offset_m and nonempty arm_joints")
    return config["robot_id"], RobotSpec(str(model_path.resolve()), config["tool_body"],
                                        offset, tuple(config["arm_joints"]))


SPECS = {
    "panda": RobotSpec("franka_emika_panda/panda.xml", "hand", (0, 0, .1),
                       tuple(f"joint{i}" for i in range(1, 8))),
    "ur5e": RobotSpec("universal_robots_ur5e/ur5e.xml", "wrist_3_link", (0, .1, 0),
                      ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                       "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")),
    "tidybot": RobotSpec("stanford_tidybot/tidybot.xml", "bracelet_link", (0, 0, -.181525),
                         tuple(f"joint_{i}" for i in range(1, 8))),
}
MARKERS = np.array(((-.018, -.011, .012), (.020, -.008, .015),
                    (.004, .022, -.018), (.011, .009, .026)))


def procedural_chain(dofs: int, rng: np.random.Generator):
    """Randomized serial arm with native MuJoCo hinge joints and inertias."""
    root = ET.Element("mujoco", model=f"random_chain_{dofs}")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", gravity="0 0 0")
    world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(world, "body", name="link0", pos="0 0 0.35")
    axes = ("0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0", "0 0 1")
    for i in range(dofs):
        length = rng.uniform(.08, .18)
        body = ET.SubElement(body, "body", name=f"link{i+1}", pos="0 0 0" if i == 0 else previous)
        ET.SubElement(body, "joint", name=f"j{i}", axis=axes[i % len(axes)], range="-2.7 2.7")
        ET.SubElement(body, "geom", type="capsule", fromto=f"0 0 0 {length} 0 0",
                      size="0.018", mass="0.3", rgba="0.65 0.75 0.85 1")
        previous = f"{length} 0 0"
    spec = RobotSpec("", f"link{dofs}", (length, 0, 0), tuple(f"j{i}" for i in range(dofs)))
    return root, spec


class RobotAdapter:
    """Expose TCP, bounded +/-XYZ moves, FK and collision veto, regardless of DoF."""

    directions = np.concatenate((np.eye(3), -np.eye(3)))

    def __init__(self, robot="chain6", seed=0, menagerie: str | Path | None = None,
                 spec: RobotSpec | None = None):
        self.name = robot
        rng = np.random.default_rng(seed)
        if robot.startswith("chain"):
            root, spec = procedural_chain(int(robot[5:]), rng)
        else:
            spec = spec or SPECS[robot]
            path = Path(spec.xml) if Path(spec.xml).is_absolute() else Path(menagerie or "") / spec.xml
            root = ET.parse(path).getroot()
            compiler = root.find("compiler")
            if compiler is None:
                compiler = ET.SubElement(root, "compiler")
            compiler.set("meshdir", str((path.parent / compiler.get("meshdir", "")).resolve()))
        self.spec = spec
        world = root.find("worldbody")
        tool = root.find(f".//body[@name='{spec.tool_body}']")
        if tool is None:
            raise ValueError(f"Unknown tool body: {spec.tool_body}")
        ET.SubElement(tool, "site", name="calibration_tcp", pos=" ".join(map(str, spec.tool_offset)))
        for i, p in enumerate(MARKERS):
            ET.SubElement(tool, "site", name=f"calibration_marker_{i}",
                          pos=" ".join(map(str, np.array(spec.tool_offset)+p+(.14, 0, 0))))
        ET.SubElement(world, "geom", name="calibration_occluder", type="box", size=".04 .04 .04",
                      pos="0 0 -10", rgba=".7 .2 .2 1", contype="0", conaffinity="0")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        if self.model.nkey:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        elif robot.startswith("chain"):
            self.data.qpos[:len(spec.joints)] = np.array((.2, -.7, 1.1, .5, -.7, .3, .1))[:len(spec.joints)]
        self.joints = np.array([self.model.joint(n).id for n in spec.joints])
        if not all(self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in self.joints):
            raise ValueError("This adapter requires declared scalar hinge joints")
        self.qadr = self.model.jnt_qposadr[self.joints]
        self.vadr = self.model.jnt_dofadr[self.joints]
        self.ranges = self.model.jnt_range[self.joints].copy()
        self.limited = self.model.jnt_limited[self.joints].astype(bool)
        self.ranges[~self.limited] = (-np.pi*2, np.pi*2)
        self.tcp = self.model.site("calibration_tcp").id
        self.marker_ids = [self.model.site(f"calibration_marker_{i}").id for i in range(4)]
        self.occluder = self.model.geom("calibration_occluder").id
        self.forward()
        self.home = self.data.qpos.copy()
        self.origin = self.position.copy()
        self.home_contacts = self.penetrations()
        self.rejections = 0
        self.joint_limit_violations = 0

    def forward(self):
        mujoco.mj_forward(self.model, self.data)

    @property
    def position(self):
        return self.data.site_xpos[self.tcp].copy()

    def jacobian(self):
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac, None, self.tcp)
        return jac[:, self.vadr]

    def penetrations(self):
        return {tuple(sorted((int(c.geom[0]), int(c.geom[1]))))
                for c in self.data.contact if c.dist < -.002}

    def move(self, delta):
        """Damped IK then sampled path veto. Never bypass joint/collision bounds."""
        start = self.data.qpos.copy()
        target = self.position+np.asarray(delta)
        if np.any(np.abs(target-self.origin) > .22):
            self.rejections += 1
            return False
        for _ in range(25):
            error = target-self.position
            if np.linalg.norm(error) < .001:
                break
            jac = self.jacobian()
            dq = jac.T @ np.linalg.solve(jac@jac.T+np.eye(3)*.0001, error)
            self.data.qpos[self.qadr] += np.clip(dq, -.08, .08)
            self.data.qpos[self.qadr] = np.clip(self.data.qpos[self.qadr], self.ranges[:, 0]+.001,
                                               self.ranges[:, 1]-.001)
            self.forward()
        solved = self.data.qpos.copy()
        acceptable = (np.linalg.norm(target-self.position) < .003 and
                      np.max(np.abs(solved[self.qadr]-start[self.qadr])) <= .6)
        if acceptable:
            for u in np.linspace(0, 1, 7):
                self.data.qpos[:] = start+(solved-start)*u
                self.forward()
                if self.penetrations()-self.home_contacts:
                    acceptable = False
                    break
        self.data.qpos[:] = solved if acceptable else start
        self.forward()
        if not acceptable:
            self.rejections += 1
        return bool(acceptable)

    def marker_visibility(self, camera):
        """MuJoCo rays through native robot geometry, plus the optional blocker."""
        mask = []
        for p in self.data.site_xpos[self.marker_ids]:
            vec = p-camera
            distance = np.linalg.norm(vec)
            hit = np.array([-1], dtype=np.int32)
            groups = np.ones(6, dtype=np.uint8)
            groups[3] = 0  # Duplicate collision approximation; visual mesh still occludes.
            first = mujoco.mj_ray(self.model, self.data, camera, vec/distance, groups, 1, -1, hit)
            # Sites lie on a small virtual standoff, so a nearby tool surface is not a blocker.
            mask.append(first < 0 or first >= distance-.045)
        return np.array(mask)

    def reset(self):
        self.data.qpos[:] = self.home
        self.rejections = self.joint_limit_violations = 0
        self.model.geom_pos[self.occluder] = (0, 0, -10)
        self.forward()
