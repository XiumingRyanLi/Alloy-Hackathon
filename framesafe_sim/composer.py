"""Compose reusable room geometry with a MuJoCo robot model."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from .rooms import RoomDefinition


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
    # A colour-coded, non-collinear rigid marker cluster centred on the tool frame.
    # The asymmetric triangle identifies correspondences and its centroid is the TCP.
    for parent in root.iter("body"):
        tool_site = parent.find("site[@name='gripperframe']")
        if tool_site is None:
            continue
        cluster = ET.SubElement(parent, "body", name="optical_marker_cluster",
                                pos=tool_site.get("pos", "0 0 0"),
                                quat=tool_site.get("quat", "1 0 0 0"))
        for colour, position, rgba in (
            ("red", "-0.045 -0.025 0.025", "1 0.04 0.04 1"),
            ("green", "0.040 -0.015 0.025", "0.04 1 0.08 1"),
            ("blue", "0.005 0.040 -0.050", "0.04 0.20 1 1"),
        ):
            ET.SubElement(cluster, "geom", name=f"optical_bead_{colour}",
                          type="sphere", pos=position, size="0.009", rgba=rgba,
                          mass="0", contype="0", conaffinity="0")
            ET.SubElement(cluster, "geom", name=f"marker_stalk_{colour}",
                          type="cylinder", fromto="0 0 0 " + position, size="0.002",
                          rgba="0.15 0.18 0.20 1", mass="0", contype="0", conaffinity="0")
            ET.SubElement(cluster, "site", name=f"optical_marker_{colour}",
                          pos=position, size="0.001", rgba=rgba)
        break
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
    return model
