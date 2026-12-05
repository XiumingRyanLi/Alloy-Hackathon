"""One JSON evidence record per run: the unit FrameSafe stores in Alloy.

The injected fault is a ground-truth label written for evaluation only; it is
kept apart from the gate's diagnosis so the two can be compared.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

from .contract import DeviceContract
from .gate import CalibrationResult, ClusterReading, Tick, Verdict
from .state import State

SCHEMA = "framesafe.run/1"


class RunRecorder:
    def __init__(self, contract: DeviceContract, setup: str):
        self.contract, self.setup = contract, setup
        self.fault: dict | None = None
        self.calibration: dict | None = None
        self.timeline: list[dict] = []
        self.unsafe_commands = 0
        self.telemetry: list[dict] = []
        self.wall_start_ns = time.time_ns()
        self._last_key: tuple | None = None

    def mark_fault(self, now_s: float, label: str) -> None:
        self.fault = {"label": label, "time_s": float(now_s)}

    def set_calibration(self, result: CalibrationResult, verdict: Verdict) -> None:
        verdict_dict = verdict.to_dict()
        for check in verdict_dict["checks"]:
            check["value"], check["limit"] = _num(check["value"]), _num(check["limit"])
        calibration = result.to_dict()
        for key in ("scale", "heldout_max_m"):
            calibration[key] = _num(calibration[key])
        self.calibration = {**calibration, "verdict": verdict_dict}

    def observe(self, now_s: float, state: State, verdict: Verdict, commanded: bool) -> None:
        if commanded and state is not State.ACTIVE:
            self.unsafe_commands += 1
        key = (state.value, verdict.diagnosis)
        if key != self._last_key:
            self._last_key = key
            self.timeline.append({"time_s": float(now_s), "state": state.value,
                                  "action": verdict.action, "diagnosis": verdict.diagnosis,
                                  "failed_checks": verdict.failed})

    def sample(self, tick: Tick, state: State, verdict: Verdict) -> None:
        """Keep the full per-tick evidence: what the gate saw and what it decided."""
        self.telemetry.append({
            "time_s": float(tick.now_s), "state": state.value, "action": verdict.action,
            "diagnosis": verdict.diagnosis,
            "checks": {c.name: {"passed": c.passed, "value": _num(c.value), "limit": _num(c.limit)}
                       for c in verdict.checks},
            "clusters": {name: _cluster(r) for name, r in tick.clusters.items()},
            "tool_sensor": None if tick.tool_sensor is None else [float(v) for v in tick.tool_sensor],
            "tool_fk_world": [float(v) for v in tick.tool_fk_world],
        })

    def _metrics(self) -> dict:
        to_diagnosis = to_resume = None
        if self.fault is not None:
            after = [e for e in self.timeline if e["time_s"] >= self.fault["time_s"]]
            diagnosed = next((e for e in after if e["diagnosis"] != "ok"), None)
            if diagnosed is not None:
                to_diagnosis = diagnosed["time_s"] - self.fault["time_s"]
                resumed = next((e for e in after if e["time_s"] > diagnosed["time_s"]
                                and e["state"] == State.ACTIVE.value), None)
                if resumed is not None:
                    to_resume = resumed["time_s"] - self.fault["time_s"]
        last = self.timeline[-1] if self.timeline else None
        return {"fault_to_diagnosis_s": to_diagnosis, "fault_to_resume_s": to_resume,
                "unsafe_commands": self.unsafe_commands,
                "final_state": None if last is None else last["state"],
                "final_diagnosis": None if last is None else last["diagnosis"]}

    def finish(self) -> dict:
        return {"schema": SCHEMA, "contract": self.contract.to_dict(),
                "contract_version": self.contract.version, "setup": self.setup,
                "wall_start_ns": self.wall_start_ns,
                "injected_fault": self.fault, "calibration": self.calibration,
                "timeline": self.timeline, "metrics": self._metrics(), "telemetry": self.telemetry}

    def save(self, directory: Path = Path("recordings/runs")) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        label = self.fault["label"] if self.fault else "none"
        path = directory / f"run-{self.setup}-{label}-{time.time_ns()}.json"
        path.write_text(json.dumps(self.finish(), indent=2, allow_nan=False))
        return path


def _num(value):
    """JSON-safe number: NaN/Infinity become null so Alloy receives valid JSON."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _cluster(reading: ClusterReading) -> dict:
    return {"tracked": reading.tracked, "visible_count": reading.visible_count,
            "rms_m": _num(reading.rms_m), "timestamp_s": float(reading.timestamp_s),
            "translation": None if reading.translation is None else [float(v) for v in reading.translation],
            "rotation": None if reading.rotation is None else [[float(v) for v in row] for row in reading.rotation]}
