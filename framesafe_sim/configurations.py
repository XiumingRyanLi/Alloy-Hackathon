"""Three reproducible Menagerie robot and tripod-camera arrangements."""

from dataclasses import dataclass, replace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .rooms import RoomDefinition


@dataclass(frozen=True)
class Configuration:
    name: str
    title: str
    model: str
    root_body: str
    mount: tuple[float, float, float]
    camera_position: tuple[float, float, float]
    port: int


CONFIGURATIONS = {
    c.name: c for c in (
        Configuration("tidybot_corner", "TidyBot · corner tripod",
                      "stanford_tidybot/tidybot.xml", "base_link",
                      (-0.85, -1.05, 0.0), (-1.65, -1.65, 1.65), 8081),
        Configuration("panda_corner", "Franka Panda · opposite tripod",
                      "franka_emika_panda/panda.xml", "link0",
                      (-0.65, -0.45, 0.45), (1.65, -1.65, 1.55), 8082),
        Configuration("ur5e_high", "UR5e · elevated rear tripod",
                      "universal_robots_ur5e/ur5e.xml", "base",
                      (0.95, -0.35, 0.45), (1.65, 1.65, 1.90), 8083),
    )
}


def configure_room(room: RoomDefinition, config: Configuration) -> RoomDefinition:
    root = ET.fromstring("<worldbody>" + room.worldbody_xml + "</worldbody>")
    for name in ("tracker_pole", "tracker_boom"):
        geom = root.find(f"geom[@name='{name}']")
        if geom is not None:
            root.remove(geom)
    for name in room.visual_hide_geom_names:
        geom = root.find(f"geom[@name='{name}']")
        if geom is not None and name not in {"or_floor", "operating_table", "operating_table_base"}:
            geom.set("group", "4")  # Obsolete hidden decor must not occlude rays.
    # Keep the active tabletop proxy aligned with the resized visual bed.
    table = root.find("geom[@name='operating_table']")
    table.set("pos", "0.28 -0.10 0.565")
    table.set("size", "0.40 0.82 0.030")
    support = root.find("geom[@name='operating_table_base']")
    support.set("pos", "0.28 -0.10 0.2675")
    support.set("size", "0.12 0.16 0.2675")
    old_mount = root.find("geom[@name='or_robot_mount']")
    old_mount.set("contype", "0")
    old_mount.set("conaffinity", "0")
    tracker = root.find("body[@name='tracking_camera']")
    if tracker is None:
        raise ValueError("The tripod configurations require a room with an external camera")
    position = np.array(config.camera_position)
    target = np.array((0.05, -0.10, 0.62))
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross((0, 0, 1), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    rotation = Rotation.from_matrix(np.column_stack((right, up, forward)))
    tracker.attrib.pop("euler", None)
    tracker.set("pos", " ".join(map(str, position)))
    tracker.set("quat", " ".join(map(str, rotation.as_quat()[[3, 0, 1, 2]])))
    # D435i mesh lenses face +Z; MuJoCo's rendered camera looks along -Z.
    camera = tracker.find("camera")
    camera.set("quat", "0 0 1 0")
    camera.set("name", "external_tracking_camera")
    for i, angle in enumerate((0, 2 * np.pi / 3, 4 * np.pi / 3)):
        foot = position.copy()
        foot[:2] += 0.34 * np.array((np.cos(angle), np.sin(angle)))
        foot[2] = 0.025
        hub = position.copy()
        hub[2] = 0.85
        ET.SubElement(root, "geom", name=f"tripod_leg_{i}", type="cylinder",
                      fromto=" ".join(map(str, [*foot, *hub])), size="0.018",
                      rgba="0.12 0.14 0.17 1", contype="1", conaffinity="1")
        ET.SubElement(root, "geom", name=f"tripod_foot_{i}", type="sphere",
                      pos=" ".join(map(str, foot)), size="0.032",
                      rgba="0.05 0.06 0.07 1", contype="1", conaffinity="1")
    ET.SubElement(root, "geom", name="tripod_column", type="cylinder",
                  fromto=" ".join(map(str, [*position[:2], 0.65, *position])),
                  size="0.016", rgba="0.22 0.24 0.27 1", contype="1", conaffinity="1")
    ET.SubElement(root, "geom", name="tripod_head", type="sphere",
                  pos=" ".join(map(str, position - (0, 0, 0.075))), size="0.04",
                  rgba="0.09 0.10 0.12 1", contype="1", conaffinity="1")
    if config.mount[2] > 0:
        ET.SubElement(root, "geom", name="robot_pedestal", type="cylinder",
                      pos=f"{config.mount[0]} {config.mount[1]} {config.mount[2]/2}",
                      size=f"0.17 {config.mount[2]/2}", rgba="0.18 0.22 0.26 1")
    # Place the reference/target markers over the resized table rather than in the floor.
    root.find("site[@name='fixed_reference']").set("pos", "0.20 0.15 0.64")
    root.find("site[@name='tracked_target']").set("pos", "0.05 -0.20 0.72")
    return replace(room, title=config.title,
                   description="RealSense D435i on a tripod, aimed down at the calibration workspace.",
                   robot_mount_position=config.mount,
                   worldbody_xml="".join(ET.tostring(c, encoding="unicode") for c in root))
