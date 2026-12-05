"""FrameSafe workflow state machine. Only ACTIVE lets the consumer act."""

from __future__ import annotations

from enum import Enum

from .contract import DeviceContract
from .gate import (FOLLOW, PAUSE, REVALIDATE, CalibrationResult, Tick, Verdict,
                   evaluate_calibration, evaluate_tick)

# Visibility and timing faults clear on their own; every resumed tick re-runs the
# reference-shift check, so a reference that moved while hidden is still caught.
TRANSIENT = {"occlusion", "poor_fit", "stale", "reference_unverifiable"}
LATCHING = {"reference_moved"}


class State(str, Enum):
    UNCONFIGURED = "UNCONFIGURED"
    TESTING = "TESTING"
    APPROVED = "APPROVED"
    ACTIVE = "ACTIVE"
    REVALIDATE = "REVALIDATE"
    PAUSED = "PAUSED"


class Workflow:
    def __init__(self, contract: DeviceContract):
        self.contract = contract
        self.state = State.UNCONFIGURED
        self.calibration: CalibrationResult | None = None
        self.last_verdict: Verdict | None = None
        self._revalidation_verdict: Verdict | None = None
        self.last_timestamp_s: float | None = None
        self.latched = False
        self.pause_reason: str | None = None
        self.transitions: list[dict] = []

    @property
    def may_act(self) -> bool:
        return self.state is State.ACTIVE

    def _go(self, state: State, time_s: float, diagnosis: str) -> None:
        if state is not self.state:
            self.transitions.append({"time_s": float(time_s), "from": self.state.value,
                                     "to": state.value, "diagnosis": diagnosis})
            self.state = state

    def start_calibration(self, now_s: float) -> bool:
        if self.latched:
            return False
        self.calibration = None
        self.last_timestamp_s = None
        self._revalidation_verdict = None
        self.last_verdict = None
        self._go(State.TESTING, now_s, "calibration_started")
        return True

    def calibration_result(self, result: CalibrationResult, now_s: float) -> Verdict:
        verdict = evaluate_calibration(self.contract, result)
        self.last_verdict = verdict
        if self.state is not State.TESTING:
            return verdict
        if verdict.action == FOLLOW:
            self.calibration = result
            self._go(State.APPROVED, now_s, verdict.diagnosis)
        else:
            self.pause_reason = verdict.diagnosis
            self._go(State.PAUSED, now_s, verdict.diagnosis)
        return verdict

    def tick(self, tick: Tick) -> Verdict:
        if self.state is State.REVALIDATE and self._revalidation_verdict is not None:
            # Calibration was discarded because of this verdict. Preserve its
            # cause and triggering checks until recalibration/reset instead of
            # replacing them with the resulting generic "not_calibrated" error.
            self.last_verdict = self._revalidation_verdict
            return self.last_verdict
        verdict = evaluate_tick(self.contract, self.calibration, tick, self.last_timestamp_s)
        tool = tick.clusters.get("tool")
        if tool is not None and tool.tracked and (
                self.last_timestamp_s is None or tool.timestamp_s > self.last_timestamp_s):
            self.last_timestamp_s = tool.timestamp_s
        self.last_verdict = verdict
        if self.state in (State.APPROVED, State.ACTIVE):
            if verdict.action == FOLLOW:
                self._go(State.ACTIVE, tick.now_s, verdict.diagnosis)
            elif verdict.action == REVALIDATE:
                self._revalidation_verdict = verdict
                self.calibration = None
                self._go(State.REVALIDATE, tick.now_s, verdict.diagnosis)
            else:
                self.latched = self.latched or verdict.diagnosis in LATCHING
                self.pause_reason = verdict.diagnosis
                self._go(State.PAUSED, tick.now_s, verdict.diagnosis)
        elif self.state is State.PAUSED and self.calibration is not None and not self.latched:
            if self.pause_reason in TRANSIENT and verdict.action == FOLLOW:
                self._go(State.ACTIVE, tick.now_s, verdict.diagnosis)
            elif verdict.action == PAUSE and verdict.diagnosis not in TRANSIENT:
                # A non-transient fault seen while paused removes the automatic resume.
                self.latched = verdict.diagnosis in LATCHING
                self.pause_reason = verdict.diagnosis
            elif verdict.action == REVALIDATE:
                self._revalidation_verdict = verdict
                self.calibration = None
                self._go(State.REVALIDATE, tick.now_s, verdict.diagnosis)
        return verdict

    def reset(self, now_s: float) -> None:
        self.calibration = None
        self.latched = False
        self.pause_reason = None
        self.last_timestamp_s = None
        self.last_verdict = None
        self._revalidation_verdict = None
        self._go(State.UNCONFIGURED, now_s, "reset")
