"""Command-line launcher for FrameSafe MuJoCo rooms."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mujoco

from .composer import load_model
from .rooms import ROOMS
from .viewer import run_browser
from .configurations import CONFIGURATIONS, configure_room


DEFAULT_MENAGERIE = Path(
    os.environ.get("FRAMESAFE_MENAGERIE", "~/robotics/models/mujoco_menagerie")
).expanduser()
DEFAULT_ROBOT_MODEL = Path(
    os.environ.get(
        "FRAMESAFE_ROBOT_MODEL",
        DEFAULT_MENAGERIE / "stanford_tidybot/tidybot.xml",
    )
).expanduser()
DEFAULT_THEATRE_GLB = Path(
    os.environ.get(
        "FRAMESAFE_THEATRE_GLB",
        "~/robotics/assets/framesafe/tevy-operating-theatre-v2/operating-theatre-v2-lod0-float.glb",
    )
).expanduser()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", choices=sorted(ROOMS), default="orthopaedic_theatre")
    parser.add_argument("--setup", choices=sorted(CONFIGURATIONS), default="tidybot_corner")
    parser.add_argument("--robot-xml", type=Path)
    parser.add_argument("--robot-root-body")
    parser.add_argument(
        "--camera-xml", type=Path,
        default=DEFAULT_MENAGERIE / "realsense_d435i/d435i.xml",
    )
    parser.add_argument("--robot-mount", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--visual-glb", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--all-rooms", action="store_true")
    return parser


def _summary(
    room_name: str,
    robot_xml: Path,
    robot_root_body: str = "base",
    robot_mount_position: tuple[float, float, float] | None = None,
    camera_xml: Path | None = None,
    setup: str | None = None,
) -> dict[str, object]:
    room = ROOMS[room_name]
    if setup is not None and room.name == "orthopaedic_theatre":
        room = configure_room(room, CONFIGURATIONS[setup])
    model = load_model(
        robot_xml,
        room,
        robot_root_body=robot_root_body,
        robot_mount_position=robot_mount_position,
        camera_xml=camera_xml,
    )
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return {
        "room": room.name,
        "title": room.title,
        "split": room.split,
        "camera_mode": room.camera_mode,
        "robot_model": str(robot_xml.expanduser().resolve()),
        "bodies": model.nbody,
        "joints": model.njnt,
        "actuators": model.nu,
        "geometries": model.ngeom,
        "reference_site_found": mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, room.reference_site
        )
        >= 0,
        "target_site_found": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, room.target_site)
        >= 0,
    }


def main() -> int:
    args = _parser().parse_args()
    config = CONFIGURATIONS[args.setup]
    if args.robot_xml is None:
        args.robot_xml = Path(os.environ.get("FRAMESAFE_ROBOT_MODEL", DEFAULT_MENAGERIE / config.model))
    if args.port is None:
        args.port = config.port
    if args.robot_root_body is None:
        args.robot_root_body = (
            "base_link" if args.robot_xml.name == "tidybot.xml"
            else "link0" if args.robot_xml.name == "panda.xml" else "base"
        )
    robot_mount_position = (
        tuple(args.robot_mount)
        if args.robot_mount is not None
        else config.mount
    )
    if args.all_rooms:
        print(
            json.dumps(
                [
                    _summary(
                        name,
                        args.robot_xml,
                        args.robot_root_body,
                        robot_mount_position,
                        args.camera_xml,
                        args.setup,
                    )
                    for name in ROOMS
                ],
                indent=2,
            )
        )
        return 0

    room = ROOMS[args.room]
    if room.name == "orthopaedic_theatre":
        room = configure_room(room, config)
    visual_glb = args.visual_glb
    if (
        visual_glb is None
        and room.name == "orthopaedic_theatre"
        and DEFAULT_THEATRE_GLB.exists()
    ):
        visual_glb = DEFAULT_THEATRE_GLB
    if visual_glb is not None:
        visual_glb = visual_glb.expanduser().resolve()
        if not visual_glb.exists():
            raise FileNotFoundError(visual_glb)
    model = load_model(
        args.robot_xml,
        room,
        robot_root_body=args.robot_root_body,
        robot_mount_position=robot_mount_position,
        camera_xml=args.camera_xml,
    )
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    if args.smoke_test:
        print(
            json.dumps(
                _summary(
                    room.name,
                    args.robot_xml,
                    args.robot_root_body,
                    robot_mount_position,
                    args.camera_xml,
                    args.setup,
                ),
                indent=2,
            )
        )
        return 0

    run_browser(
        model,
        data,
        title=room.title,
        description=room.description,
        camera_mode=room.camera_mode,
        host=args.host,
        port=args.port,
        visual_glb=str(visual_glb) if visual_glb is not None else None,
        hidden_geom_names=room.visual_hide_geom_names,
        robot_label={"tidybot.xml": "Stanford TidyBot", "panda.xml": "Franka Panda",
                     "ur5e.xml": "Universal Robots UR5e"}.get(args.robot_xml.name, "Robot"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
