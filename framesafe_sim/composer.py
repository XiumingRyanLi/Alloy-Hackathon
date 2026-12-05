"""Compose reusable room geometry with a MuJoCo robot model."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .rooms import RoomDefinition
from .tracker import MARKER_NAMES, PATTERN, COLOURS


_MESHDIR_RE = re.compile(r'meshdir="([^"]+)"')


def compose_xml(robot_xml: Path, room: RoomDefinition, camera_xml: Path | None = None) -> str:
    """Return a standalone MJCF string containing the robot and selected room."""

    robot_xml = robot_xml.expanduser().resolve()
    xml = robot_xml.read_text()
    if "</worldbody>" not in xml:
        raise ValueError(f"Robot model has no worldbody: {robot_xml}")

    def absolute_meshdir(match: re.Match[str]) -> str:
        meshdir = Path(match.group(1))
        if not meshdir.is_absolute():
            meshdir = (robot_xml.parent / meshdir).resolve()
        return f'meshdir="{meshdir}"'

    xml = _MESHDIR_RE.sub(absolute_meshdir, xml, count=1)
    xml = xml.replace("</worldbody>", f"{room.worldbody_xml}\n  </worldbody>", 1)
    if camera_xml is None:
        return xml

    root = ET.fromstring(xml)
    camera_xml = camera_xml.expanduser().resolve()
    camera = ET.parse(camera_xml).getroot()
    compiler = camera.find("compiler")
    meshdir = camera_xml.parent / compiler.get("meshdir", "")
    # Namespace camera defaults so they cannot inherit robot mesh scales/classes.
    classes = {
        e.get("class"): "camera/" + e.get("class")
        for e in camera.iter("default") if e.get("class")
    }
    for element in camera.iter():
        for attr in ("class", "childclass"):
            if element.get(attr) in classes:
                element.set(attr, classes[element.get(attr)])
    for mesh in camera.findall("asset/mesh"):
        filename = mesh.get("file")
        mesh.set("name", mesh.get("name", Path(filename).stem))
        mesh.set("file", str((meshdir / filename).resolve()))
        # Presentation scale: make the small D435i legible in the room view.
        mesh.set("scale", "3 3 3")
    for section in ("asset", "default"):
        destination = root.find(section)
        if destination is None:
            destination = ET.SubElement(root, section)
        destination.extend(list(camera.find(section)))
    tracker = root.find(".//body[@name='tracking_camera']")
    if tracker is not None:
        for geom in list(tracker.findall("geom")):
            tracker.remove(geom)
        old_site = tracker.find("site")
        if old_site is not None:
            old_site.set("name", "tracking_camera_frame")
        tracker.append(camera.find("worldbody/body"))
    if root.get("model") == "tidybot":
        wrist = root.find(".//body[@name='bracelet_link']")
        ET.SubElement(wrist, "site", name="gripperframe", pos="0 0 -0.181525", size="0.01")
        base = root.find(".//body[@name='base_link']")
        ET.SubElement(base, "site", name="robot_base_frame", pos="0 0 0.35", size="0.01")
    elif root.get("model") == "panda":
        ET.SubElement(root.find(".//body[@name='hand']"), "site",
                      name="gripperframe", pos="0 0 0.10", size="0.01")
        ET.SubElement(root.find(".//body[@name='link0']"), "site",
                      name="robot_base_frame", size="0.01")
    elif root.get("model") == "ur5e":
        attachment = root.find(".//site[@name='attachment_site']")
        ET.SubElement(root.find(".//body[@name='wrist_3_link']"), "site",
                      name="gripperframe", pos=attachment.get("pos"), size="0.01")
        ET.SubElement(root.find(".//body[@name='base']"), "site",
                      name="robot_base_frame", size="0.01")
    for parent in [root.find("worldbody"), *list(root.iter("body"))]:
        for site_name, prefix in (("gripperframe", "optical"),
                                  ("tracked_target", "target"),
                                  ("robot_base_frame", "base_reference")):
            site = parent.find(f"site[@name='{site_name}']")
            if site is None:
                continue
            position = [float(v) for v in site.get("pos", "0 0 0").split()]
            if prefix == "base_reference":
                camera_position = np.array([float(v) for v in tracker.get("pos").split()])
                towards_camera = camera_position-np.array(room.robot_mount_position)
                towards_camera[2] = 0
                towards_camera *= .32/np.linalg.norm(towards_camera)
                quaternion = np.array([float(v) for v in parent.get("quat", "1 0 0 0").split()])
                local_offset = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).inv().apply(towards_camera)
                local_offset[2] = .20
                origin = position.copy()
                position = (np.array(position)+local_offset).tolist()
                ET.SubElement(parent, "geom", name="base_reference_bracket", type="cylinder",
                              fromto=" ".join(map(str, [*origin, *position])), size="0.005",
                              rgba="0.20 0.22 0.25 1", mass="0", contype="0", conaffinity="0")
            cluster = ET.SubElement(parent, "body", name=f"{prefix}_marker_cluster",
                                    pos=" ".join(map(str, position)),
                                    quat=site.get("quat", "1 0 0 0"))
            if prefix == "optical":
                ET.SubElement(cluster, "geom", name="optical_cluster_mount", type="cylinder",
                              pos="0 0 -0.07", size="0.003 0.07", mass="0",
                              rgba="0.2 0.22 0.25 1", contype="0", conaffinity="0", group="5")
            for colour, offset, rgba in zip(MARKER_NAMES, PATTERN, COLOURS):
                point = " ".join(map(str, offset))
                ET.SubElement(cluster, "geom", name=f"{prefix}_bead_{colour}",
                              type="sphere", pos=point, size="0.009", group="5",
                              rgba=" ".join(map(str, rgba)), mass="0", contype="0", conaffinity="0")
                ET.SubElement(cluster, "geom", name=f"{prefix}_stalk_{colour}",
                              type="cylinder", fromto="0 0 0 " + point, size="0.002", group="5",
                              rgba="0.15 0.18 0.20 1", mass="0", contype="0", conaffinity="0")
                ET.SubElement(cluster, "site", name=f"{prefix}_marker_{colour}",
                              pos=point, size="0.001", rgba=" ".join(map(str, rgba)))
    ET.SubElement(root.find("worldbody"), "geom", name="tracker_occluder", type="box",
                  pos="0 0 -5", size="0.55 0.55 0.015", rgba="0.25 0.35 0.45 0.8",
                  contype="0", conaffinity="0")
    return ET.tostring(root, encoding="unicode")


def load_model(
    robot_xml: Path,
    room: RoomDefinition,
    *,
    robot_root_body: str = "base",
    robot_mount_position: tuple[float, float, float] | None = None,
    camera_xml: Path | None = None,
) -> mujoco.MjModel:
    """Load a composed room and robot as a MuJoCo model."""

    model = mujoco.MjModel.from_xml_string(compose_xml(robot_xml, room, camera_xml))
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot_root_body)
    if body_id < 0:
        raise ValueError(f"Robot root body {robot_root_body!r} was not found")
    model.body_pos[body_id] = robot_mount_position or room.robot_mount_position
    cluster = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "optical_marker_cluster")
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tracking_camera")
    if cluster >= 0 and camera >= 0:
        # Design a fixed standoff facing the tracker at the home pose, then freeze it.
        data = mujoco.MjData(model)
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        direction = data.xpos[camera]-data.xpos[cluster]
        direction *= .14/np.linalg.norm(direction)
        parent = model.body_parentid[cluster]
        model.body_pos[cluster] += data.xmat[parent].reshape(3, 3).T @ direction
        local_offset = data.xmat[cluster].reshape(3, 3).T @ direction
        mount = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "optical_cluster_mount")
        model.geom_pos[mount] = -local_offset/2
        model.geom_quat[mount] = Rotation.align_vectors(
            [-local_offset/np.linalg.norm(local_offset)], [[0, 0, 1]]
        )[0].as_quat()[[3, 0, 1, 2]]
    return model
