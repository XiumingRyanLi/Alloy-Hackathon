"""Deterministic event gate for simulation-only calibration recovery.

The gate owns permission to enter calibration.  Learned policies and remote
supervisors may propose a recovery, but cannot override these invariants.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Callable


class GateAction(StrEnum):
    CONTINUE = "continue"
    RECALIBRATE = "recalibrate"
    WAIT_FOR_TRACKING = "wait_for_tracking"
    HUMAN_REVIEW = "human_review"


class RuntimeState(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    PARKING = "parking"
    CALIBRATION_ZONE = "calibration_zone"
    RECALIBRATING = "recalibrating"
    VALIDATING = "validating"
    RESUMED = "resumed"
    WAITING = "waiting"
    HUMAN_REVIEW = "human_review"


@dataclass(frozen=True)
class EventEvidence:
    """Observable evidence only; injected event labels are excluded."""

    capture_age_s: float
    visible_markers: int
    transform_residual_mm: float
    fixed_reference_shift_mm: float
    robot_base_shift_mm: float
    robot_base_verified: bool
    calibration_zone_confirmed: bool
    patient_zone_clear: bool


@dataclass(frozen=True)
class GateDecision:
    action: GateAction
    reason: str
    calibration_permitted: bool


def decide(evidence: EventEvidence) -> GateDecision:
    """Route observable events and fail closed on unverifiable geometry."""

    if not evidence.robot_base_verified or evidence.robot_base_shift_mm >= 3.0:
        return GateDecision(GateAction.HUMAN_REVIEW, "robot_base_changed", False)
    if evidence.fixed_reference_shift_mm >= 3.0:
        return GateDecision(GateAction.HUMAN_REVIEW, "fixed_reference_changed", False)
    if evidence.capture_age_s > 0.1:
        return GateDecision(GateAction.WAIT_FOR_TRACKING, "tracking_stale", False)
    if evidence.visible_markers < 3:
        return GateDecision(GateAction.WAIT_FOR_TRACKING, "tracking_occluded", False)
    if evidence.transform_residual_mm >= 3.0:
        permitted = evidence.calibration_zone_confirmed and evidence.patient_zone_clear
        return GateDecision(
            GateAction.RECALIBRATE if permitted else GateAction.HUMAN_REVIEW,
            "camera_transform_changed" if permitted else "calibration_zone_not_safe",
            permitted,
        )
    return GateDecision(GateAction.CONTINUE, "evidence_within_contract", False)


@dataclass
class RecoveryResult:
    decision: GateDecision
    states: list[str]
    resumed: bool
    accepted: bool
    calibration_attempted: bool
    calibrated_in_patient_zone: bool
    calibration: dict | None = None

    def to_dict(self):
        return {
            "decision": {**asdict(self.decision), "action": self.decision.action.value},
            "states": self.states,
            "resumed": self.resumed,
            "accepted": self.accepted,
            "calibration_attempted": self.calibration_attempted,
            "calibrated_in_patient_zone": self.calibrated_in_patient_zone,
            "calibration": self.calibration,
        }


class GatedRecoveryController:
    """Execute a bounded recovery after the deterministic gate has decided."""

    def handle(self, evidence: EventEvidence,
               recalibrate: Callable[[], dict] | None = None) -> RecoveryResult:
        decision = decide(evidence)
        states = [RuntimeState.ACTIVE.value]
        if decision.action == GateAction.CONTINUE:
            return RecoveryResult(decision, states, True, True, False, False)

        states.append(RuntimeState.PAUSED.value)
        if decision.action == GateAction.WAIT_FOR_TRACKING:
            states.append(RuntimeState.WAITING.value)
            return RecoveryResult(decision, states, False, False, False, False)
        if decision.action == GateAction.HUMAN_REVIEW:
            states.append(RuntimeState.HUMAN_REVIEW.value)
            return RecoveryResult(decision, states, False, False, False, False)
        if not decision.calibration_permitted or recalibrate is None:
            states.append(RuntimeState.HUMAN_REVIEW.value)
            return RecoveryResult(decision, states, False, False, False, False)

        # In the simulation, these states stand in for a validated encoder-only
        # retreat and an independent occupancy interlock.  No physical motion is
        # commanded by this module.
        states.extend((RuntimeState.PARKING.value, RuntimeState.CALIBRATION_ZONE.value,
                       RuntimeState.RECALIBRATING.value))
        calibrated_in_patient_zone = not evidence.patient_zone_clear
        calibration = recalibrate()
        states.append(RuntimeState.VALIDATING.value)
        accepted = bool(calibration.get("accepted", False))
        resumed = accepted and not calibrated_in_patient_zone
        states.append((RuntimeState.RESUMED if resumed else RuntimeState.HUMAN_REVIEW).value)
        return RecoveryResult(decision, states, resumed, accepted, True,
                              calibrated_in_patient_zone, calibration)
