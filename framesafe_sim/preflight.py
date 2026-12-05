"""Headless FrameSafe preflight: calibrate, inject one fault, record the gate's response.

python -m framesafe_sim.preflight --setup tidybot_corner --fault camera

Simulation only. The fault label is written to the run record as ground truth;
the gate never sees it.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys

import mujoco

from framesafe.contract import DEFAULT_CONTRACT_PATH, load_contract
from framesafe.evidence import RunRecorder
from framesafe.mcap_export import export_run
from framesafe.report import write_report
from framesafe.state import State

from .calibration import CalibrationDemo
from .cli import DEFAULT_MENAGERIE
from .composer import load_model
from .configurations import CONFIGURATIONS, configure_room
from .rooms import ROOMS

FAULTS = ("none", "units", "stale", "occlusion", "camera", "reference")
RENDER_DT = 1.0 / 30.0
CALIBRATION_TIMEOUT_S = 300.0
SETTLE_BEFORE_FAULT_S = 2.0


class _Handle:
    """Accepts any attribute assignment and UI callback registration, renders nothing."""

    def on_click(self, *_):
        return None

    def on_update(self, *_):
        return None


class _Namespace:
    def __getattr__(self, name):
        if name == "add_folder":
            return lambda *a, **k: nullcontext()
        return lambda *a, **k: _Handle()


class _NullServer:
    def __init__(self):
        self.scene, self.gui = _Namespace(), _Namespace()


def build_scene(setup: str):
    config = CONFIGURATIONS[setup]
    robot_xml = Path(os.environ.get("FRAMESAFE_ROBOT_MODEL", DEFAULT_MENAGERIE / config.model))
    root_body = ("base_link" if robot_xml.name == "tidybot.xml"
                 else "link0" if robot_xml.name == "panda.xml" else "base")
    room = configure_room(ROOMS["orthopaedic_theatre"], config)
    model = load_model(robot_xml, room, robot_root_body=root_body,
                       robot_mount_position=config.mount,
                       camera_xml=DEFAULT_MENAGERIE / "realsense_d435i/d435i.xml")
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def _advance(demo: CalibrationDemo, model, data, seconds: float) -> None:
    steps = max(1, round(RENDER_DT / model.opt.timestep))
    for _ in range(max(1, round(seconds / RENDER_DT))):
        for _ in range(steps):
            demo.advance_motion(model.opt.timestep)
            mujoco.mj_step(model, data)
        demo.tick(RENDER_DT)
        mujoco.mj_forward(model, data)


def run_preflight(setup: str, fault: str, seconds: float, out: Path,
                  contract_path: Path = DEFAULT_CONTRACT_PATH) -> dict:
    if fault not in FAULTS:
        raise ValueError(f"fault must be one of {FAULTS}")
    model, data = build_scene(setup)
    contract = load_contract(contract_path)
    recorder = RunRecorder(contract, setup)
    demo = CalibrationDemo(_NullServer(), model, data, contract=contract, recorder=recorder)
    demo.actions.append("calibrate")
    _advance(demo, model, data, RENDER_DT)
    while demo.workflow.state is State.TESTING and data.time < CALIBRATION_TIMEOUT_S:
        _advance(demo, model, data, 1.0)
    _advance(demo, model, data, SETTLE_BEFORE_FAULT_S)
    if fault != "none":
        demo.actions.append(fault)
    _advance(demo, model, data, seconds)
    record = recorder.finish()
    record["calibration_status"] = demo.status
    path = recorder.save(out)
    record["path"] = str(path)
    folder = export_run(record, out.parent / "alloy")
    record["alloy_folder"] = str(folder)
    record["report"] = write_report(folder)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--setup", choices=sorted(CONFIGURATIONS), default="tidybot_corner")
    parser.add_argument("--fault", choices=FAULTS, default="none")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--out", type=Path, default=Path("recordings/runs"))
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT_PATH)
    parser.add_argument("--upload", action="store_true",
                        help="upload the MCAP folder to Alloy Storage (needs ALLOY_API_KEY, ALLOY_DATA_URL)")
    args = parser.parse_args(argv)
    record = run_preflight(args.setup, args.fault, args.seconds, args.out, args.contract)
    m = record["metrics"]
    diag = m["fault_to_diagnosis_s"]
    print(f"{args.setup} {args.fault} → {m['final_state']}/{m['final_diagnosis']} · "
          f"fault→diagnosis {'-' if diag is None else f'{diag:.2f}s'} · "
          f"unsafe commands {m['unsafe_commands']} · {record['path']}")
    report = record["report"]
    print(f"report ({report['source']}, validated={report['validated']}): {report['summary']}")
    if args.upload:
        from framesafe.alloy_upload import upload_run
        uploaded = upload_run(Path(record["alloy_folder"]))
        print(f"Alloy Storage: {uploaded['prefix']} ({len(uploaded['keys'])} files)")
    calibrated = record["calibration"] is not None and record["calibration"]["verdict"]["action"] == "follow"
    return 0 if calibrated else 1


if __name__ == "__main__":
    sys.exit(main())
