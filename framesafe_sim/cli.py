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


DEFAULT_SO101_MODEL = Path(
    os.environ.get(
        "FRAMESAFE_SO101_MODEL",
        "~/robotics/models/SO-ARM100/Simulation/SO101/so101_new_calib.xml",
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
    parser.add_argument("--robot-xml", type=Path, default=DEFAULT_SO101_MODEL)
    parser.add_argument("--robot-root-body", default="base")
    parser.add_argument("--visual-glb", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--all-rooms", action="store_true")
    return parser


def _summary(
    room_name: str,
    robot_xml: Path,
    robot_root_body: str = "base",
) -> dict[str, object]:
    room = ROOMS[room_name]
    model = load_model(robot_xml, room, robot_root_body=robot_root_body)
    data = mujoco.MjData(model)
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
    if args.all_rooms:
        print(
            json.dumps(
                [_summary(name, args.robot_xml, args.robot_root_body) for name in ROOMS],
                indent=2,
            )
        )
        return 0

    room = ROOMS[args.room]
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
    model = load_model(args.robot_xml, room, robot_root_body=args.robot_root_body)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if args.smoke_test:
        print(json.dumps(_summary(room.name, args.robot_xml, args.robot_root_body), indent=2))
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
        hide_from_geom_name=room.floor_geom_name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
