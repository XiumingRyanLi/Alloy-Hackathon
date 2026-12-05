"""Deterministic gate: calibration acceptance and per-tick verdicts with diagnosis.

The gate sees only what a real integration would see: tracker readings in the
sensor frame, the robot's own forward-kinematic tool position, and the approved
calibration. It never reads simulator ground truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .contract import DeviceContract

FOLLOW, REVALIDATE, PAUSE = "follow", "revalidate", "pause"


@dataclass
class Check:
    name: str
    passed: bool
    value: float | None = None
    limit: float | None = None


@dataclass
class Verdict:
    action: str
    diagnosis: str
    checks: list[Check] = field(default_factory=list)

    @property
    def failed(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {"action": self.action, "diagnosis": self.diagnosis,
                "checks": [asdict(c) for c in self.checks]}


@dataclass
class ClusterReading:
    """One marker cluster as reported by the tracker, in sensor units and frame."""
    tracked: bool
    visible_count: int
    rms_m: float | None
    rotation: np.ndarray | None
    translation: np.ndarray | None
    timestamp_s: float

    @classmethod
    def from_evidence(cls, frame: dict) -> "ClusterReading":
        tracked = bool(frame.get("tracked")) and frame.get("position_camera_m") is not None
        return cls(tracked, len(frame.get("visible_ids") or []), frame.get("rms_m"),
                   np.array(frame["rotation_camera"], float) if tracked else None,
                   np.array(frame["position_camera_m"], float) if tracked else None,
                   float(frame.get("timestamp_s", 0.0)))


@dataclass
class CalibrationResult:
    """Solved sensor-to-robot transform: world = scale * R @ sensor + t."""
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    fit_points: int
    heldout_max_m: float
    reference: ClusterReading | None

    def to_world(self, sensor_point: np.ndarray) -> np.ndarray:
        return self.scale * self.rotation @ np.asarray(sensor_point, float) + self.translation

    def to_dict(self) -> dict:
        ref = self.reference
        return {"scale": self.scale, "rotation": self.rotation.tolist(),
                "translation": self.translation.tolist(), "fit_points": self.fit_points,
                "heldout_max_m": self.heldout_max_m,
                "reference_translation": None if ref is None or not ref.tracked else ref.translation.tolist()}

    @classmethod
    def from_record(cls, record: dict) -> "CalibrationResult":
        frames = record.get("tracker_frames") or []
        reference = None
        if frames and "base_reference" in frames[-1]:
            reference = ClusterReading.from_evidence(frames[-1]["base_reference"])
        return cls(float(record["scale"]), np.array(record["rotation"], float),
                   np.array(record["translation"], float), int(record["fit_points"]),
                   float(record["heldout_max_m"]), reference)


@dataclass
class Tick:
    now_s: float
    clusters: dict[str, ClusterReading]
    tool_sensor: np.ndarray | None
    tool_fk_world: np.ndarray


def evaluate_calibration(contract: DeviceContract, result: CalibrationResult) -> Verdict:
    ratio = result.scale / contract.expected_scale
    ref_ok = result.reference is not None and result.reference.tracked
    checks = [
        (Check("fit_points", result.fit_points >= contract.min_fit_points,
               result.fit_points, contract.min_fit_points), "insufficient_coverage"),
        (Check("heldout_max_m", result.heldout_max_m <= contract.heldout_tol_m,
               result.heldout_max_m, contract.heldout_tol_m), "heldout_error"),
        (Check("unit_scale", abs(ratio - 1) <= contract.scale_tol,
               result.scale, contract.expected_scale), "units_mismatch"),
        (Check("reference_captured", ref_ok), "reference_unverifiable"),
    ]
    for check, diagnosis in checks:
        if not check.passed:
            return Verdict(PAUSE, diagnosis, [c for c, _ in checks])
    return Verdict(FOLLOW, "ok", [c for c, _ in checks])


def evaluate_tick(contract: DeviceContract, calibration: CalibrationResult | None,
                  tick: Tick, last_timestamp_s: float | None) -> Verdict:
    checks: list[Check] = []
    if calibration is None:
        return Verdict(PAUSE, "not_calibrated", [Check("calibration_approved", False)])
    checks.append(Check("calibration_approved", True))

    for name in contract.required_clusters:
        reading = tick.clusters.get(name)
        seen = reading is not None and reading.tracked and reading.visible_count >= contract.min_visible_beads
        checks.append(Check(f"{name}_tracked", seen,
                            None if reading is None else reading.visible_count, contract.min_visible_beads))
        if not seen:
            return Verdict(PAUSE, "reference_unverifiable" if name == "base_reference" else "occlusion", checks)
        fit_ok = reading.rms_m is not None and reading.rms_m <= contract.max_rms_m
        checks.append(Check(f"{name}_rms_m", fit_ok, reading.rms_m, contract.max_rms_m))
        if not fit_ok:
            return Verdict(PAUSE, "poor_fit", checks)

    tool = tick.clusters["tool"]
    age = tick.now_s - tool.timestamp_s
    fresh = age <= contract.max_age_s and (last_timestamp_s is None or tool.timestamp_s > last_timestamp_s)
    checks.append(Check("tool_age_s", fresh, age, contract.max_age_s))
    if not fresh or tick.tool_sensor is None:
        return Verdict(PAUSE, "stale" if not fresh else "occlusion", checks)

    fk = np.asarray(tick.tool_fk_world, float)
    error = float(np.linalg.norm(calibration.to_world(tick.tool_sensor) - fk))
    agree = error <= contract.agreement_tol_m
    checks.append(Check("tool_agreement_m", agree, error, contract.agreement_tol_m))

    ref_now, ref_cal = tick.clusters.get("base_reference"), calibration.reference
    if ref_now is None or not ref_now.tracked or ref_cal is None or not ref_cal.tracked:
        return Verdict(FOLLOW if agree else PAUSE, "ok" if agree else "reference_unverifiable", checks)
    shift = float(calibration.scale * np.linalg.norm(ref_now.translation - ref_cal.translation))
    ref_still = shift <= contract.reference_tol_m
    checks.append(Check("reference_shift_m", ref_still, shift, contract.reference_tol_m))

    if agree:
        return Verdict(FOLLOW, "ok", checks) if ref_still else Verdict(PAUSE, "reference_moved", checks)
    if not ref_still:
        # Undo the rigid sensor motion implied by the fixed reference, then re-test agreement.
        r0, t0, r1, t1 = ref_cal.rotation, ref_cal.translation, ref_now.rotation, ref_now.translation
        corrected = r0 @ r1.T @ (np.asarray(tick.tool_sensor, float) - t1) + t0
        corrected_error = float(np.linalg.norm(calibration.to_world(corrected) - fk))
        explained = corrected_error <= contract.agreement_tol_m
        checks.append(Check("reference_explains_error_m", explained, corrected_error, contract.agreement_tol_m))
        if explained:
            return Verdict(REVALIDATE, "camera_moved", checks)
    return Verdict(PAUSE, "frame_or_unit_error", checks)
