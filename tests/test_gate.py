"""Deterministic calibration acceptance and per-tick gate."""

import unittest

import numpy as np

from framesafe.contract import load_contract
from framesafe.gate import (CalibrationResult, ClusterReading, Tick,
                            evaluate_calibration, evaluate_tick)

CONTRACT = load_contract()
TOOL = np.array((0.1, 0.2, 0.5))
REF = np.array((0.3, 0.0, 0.0))


def reading(translation=None, rotation=None, tracked=True, visible=4, rms=0.0002, t=1.0):
    if not tracked:
        return ClusterReading(False, min(visible, 2), None, None, None, t)
    return ClusterReading(True, visible, rms,
                          np.eye(3) if rotation is None else rotation,
                          np.array(translation, float), t)


def calibration(scale=1.0, fit_points=40, heldout=0.001, reference=True):
    return CalibrationResult(scale, np.eye(3), np.zeros(3), fit_points, heldout,
                             reading(REF) if reference else None)


def tick(tool_sensor=TOOL, ref=None, tool=None, now=1.0, fk=TOOL):
    return Tick(now, {"tool": tool or reading(tool_sensor),
                      "base_reference": ref or reading(REF)},
                None if tool_sensor is None else np.array(tool_sensor, float), np.array(fk, float))


def rot_z(deg):
    a = np.deg2rad(deg)
    return np.array(((np.cos(a), -np.sin(a), 0), (np.sin(a), np.cos(a), 0), (0, 0, 1)))


class CalibrationTests(unittest.TestCase):
    def test_calibration_ok(self):
        v = evaluate_calibration(CONTRACT, calibration())
        self.assertEqual((v.action, v.diagnosis), ("follow", "ok"))

    def test_calibration_units_mismatch(self):
        v = evaluate_calibration(CONTRACT, calibration(scale=0.001))
        self.assertEqual((v.action, v.diagnosis), ("pause", "units_mismatch"))

    def test_calibration_heldout(self):
        self.assertEqual(evaluate_calibration(CONTRACT, calibration(heldout=0.004)).diagnosis,
                         "heldout_error")

    def test_calibration_coverage(self):
        self.assertEqual(evaluate_calibration(CONTRACT, calibration(fit_points=10)).diagnosis,
                         "insufficient_coverage")

    def test_calibration_reports_all_checks(self):
        v = evaluate_calibration(CONTRACT, calibration(fit_points=10, scale=0.001))
        failed = [c.name for c in v.checks if not c.passed]
        self.assertIn("fit_points", failed)
        self.assertIn("unit_scale", failed)

    def test_from_record_ignores_nan_rows(self):
        frame = {"tracked": True, "visible_ids": ["red", "green", "blue"], "rms_m": 0.0003,
                 "position_camera_m": [0.3, 0, 0], "rotation_camera": np.eye(3).tolist(),
                 "timestamp_s": 4.0}
        record = {"scale": 0.999, "rotation": np.eye(3).tolist(), "translation": [0, 0, 0],
                  "fit_points": 38, "heldout_max_m": 0.0012,
                  "observations": [[None, [0, 0, 0], None, None]],
                  "tracker_frames": [{"tool": frame, "base_reference": frame}]}
        result = CalibrationResult.from_record(record)
        self.assertAlmostEqual(result.scale, 0.999)
        self.assertEqual(result.reference.visible_count, 3)
        np.testing.assert_allclose(result.reference.translation, (0.3, 0, 0))


class TickTests(unittest.TestCase):
    def check(self, verdict, action, diagnosis):
        self.assertEqual((verdict.action, verdict.diagnosis), (action, diagnosis))

    def test_tick_follow(self):
        self.check(evaluate_tick(CONTRACT, calibration(), tick(), 0.9), "follow", "ok")

    def test_tick_not_calibrated(self):
        self.check(evaluate_tick(CONTRACT, None, tick(), None), "pause", "not_calibrated")

    def test_tick_tool_occluded(self):
        v = evaluate_tick(CONTRACT, calibration(), tick(tool_sensor=None, tool=reading(tracked=False)), None)
        self.check(v, "pause", "occlusion")

    def test_tick_reference_occluded(self):
        v = evaluate_tick(CONTRACT, calibration(), tick(ref=reading(tracked=False)), None)
        self.check(v, "pause", "reference_unverifiable")

    def test_tick_poor_fit(self):
        v = evaluate_tick(CONTRACT, calibration(), tick(tool=reading(TOOL, rms=0.002)), None)
        self.check(v, "pause", "poor_fit")

    def test_tick_stale_age(self):
        v = evaluate_tick(CONTRACT, calibration(), tick(tool=reading(TOOL, t=1.0), now=1.2), None)
        self.check(v, "pause", "stale")

    def test_tick_stale_repeat(self):
        self.check(evaluate_tick(CONTRACT, calibration(), tick(), 1.0), "pause", "stale")

    def test_tick_first_tick_no_last(self):
        self.check(evaluate_tick(CONTRACT, calibration(), tick(), None), "follow", "ok")

    def test_tick_camera_moved(self):
        r, shift = rot_z(10), np.array((0.05, -0.02, 0.01))
        moved_tool = r @ TOOL + shift
        moved_ref = reading(r @ REF + shift, rotation=r)
        v = evaluate_tick(CONTRACT, calibration(), tick(tool_sensor=moved_tool, ref=moved_ref), None)
        self.check(v, "revalidate", "camera_moved")

    def test_tick_reference_moved(self):
        v = evaluate_tick(CONTRACT, calibration(), tick(ref=reading(REF + (0.03, 0, 0))), None)
        self.check(v, "pause", "reference_moved")

    def test_tick_units_runtime(self):
        v = evaluate_tick(CONTRACT, calibration(),
                          tick(tool_sensor=TOOL * 1000, ref=reading(REF * 1000)), None)
        self.check(v, "pause", "frame_or_unit_error")

    def test_tick_unknown_frame_error(self):
        v = evaluate_tick(CONTRACT, calibration(), tick(tool_sensor=TOOL * (1, -1, 1)), None)
        self.check(v, "pause", "frame_or_unit_error")

    def test_verdict_to_dict(self):
        d = evaluate_tick(CONTRACT, calibration(), tick(), None).to_dict()
        self.assertEqual(d["action"], "follow")
        self.assertTrue(all("name" in c and "passed" in c for c in d["checks"]))


if __name__ == "__main__":
    unittest.main()
