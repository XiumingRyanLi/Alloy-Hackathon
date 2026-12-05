"""One JSON evidence record per run: the unit FrameSafe stores in Alloy.

The injected fault is a ground-truth label written for evaluation only; it is
kept apart from the gate's diagnosis so the two can be compared.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from .contract import DeviceContract
from .gate import CalibrationResult, Verdict
from .state import State

SCHEMA = "framesafe.run/1"


class RunRecorder:
    def __init__(self, contract: DeviceContract, setup: str):
        self.contract, self.setup = contract, setup
        self.fault: dict | None = None
        self.calibration: dict | None = None
        self.timeline: list[dict] = []
        self.unsafe_commands = 0
        self._last_key: tuple | None = None

    def mark_fault(self, now_s: float, label: str) -> None:
        self.fault = {"label": label, "time_s": float(now_s)}

    def set_calibration(self, result: CalibrationResult, verdict: Verdict) -> None:
        self.calibration = {**result.to_dict(), "verdict": verdict.to_dict()}

    def observe(self, now_s: float, state: State, verdict: Verdict, commanded: bool) -> None:
        if commanded and state is not State.ACTIVE:
            self.unsafe_commands += 1
        key = (state.value, verdict.diagnosis)
        if key != self._last_key:
            self._last_key = key
            self.timeline.append({"time_s": float(now_s), "state": state.value,
                                  "action": verdict.action, "diagnosis": verdict.diagnosis,
                                  "failed_checks": verdict.failed})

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
                "injected_fault": self.fault, "calibration": self.calibration,
                "timeline": self.timeline, "metrics": self._metrics()}

    def save(self, directory: Path = Path("recordings/runs")) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        label = self.fault["label"] if self.fault else "none"
        path = directory / f"run-{self.setup}-{label}-{time.time_ns()}.json"
        path.write_text(json.dumps(self.finish(), indent=2))
        return path
