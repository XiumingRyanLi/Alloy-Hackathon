"""Compose reusable room geometry with a MuJoCo robot model."""

from __future__ import annotations

import re
from pathlib import Path

import mujoco

from .rooms import RoomDefinition


_MESHDIR_RE = re.compile(r'meshdir="([^"]+)"')


def compose_xml(robot_xml: Path, room: RoomDefinition) -> str:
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
    return xml


def load_model(
    robot_xml: Path,
    room: RoomDefinition,
    *,
    robot_root_body: str = "base",
    robot_mount_position: tuple[float, float, float] | None = None,
) -> mujoco.MjModel:
    """Load a composed room and robot as a MuJoCo model."""

    model = mujoco.MjModel.from_xml_string(compose_xml(robot_xml, room))
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot_root_body)
    if body_id < 0:
        raise ValueError(f"Robot root body {robot_root_body!r} was not found")
    model.body_pos[body_id] = robot_mount_position or room.robot_mount_position
    return model
