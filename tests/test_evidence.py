"""Run evidence record: timeline, unsafe-command count, fault timings, JSON."""

import json
import tempfile
import unittest
from pathlib import Path

from framesafe.contract import load_contract
from framesafe.evidence import RunRecorder
from framesafe.gate import Verdict, evaluate_calibration
from framesafe.state import State
from tests.test_gate import calibration

CONTRACT = load_contract()
OK = Verdict("follow", "ok")
OCCL = Verdict("pause", "occlusion")


class EvidenceTests(unittest.TestCase):
    def test_timeline_dedupes(self):
        rec = RunRecorder(CONTRACT, "tidybot_corner")
        for t in (1.0, 1.1, 1.2):
            rec.observe(t, State.ACTIVE, OK, commanded=True)
        rec.observe(1.3, State.PAUSED, OCCL, commanded=False)
        self.assertEqual(len(rec.finish()["timeline"]), 2)

    def test_unsafe_commands_counted(self):
        rec = RunRecorder(CONTRACT, "s")
        rec.observe(1.0, State.PAUSED, OCCL, commanded=True)
        rec.observe(1.1, State.ACTIVE, OK, commanded=True)
        self.assertEqual(rec.finish()["metrics"]["unsafe_commands"], 1)

    def test_fault_timings(self):
        rec = RunRecorder(CONTRACT, "s")
        rec.observe(1.0, State.ACTIVE, OK, commanded=True)
        rec.mark_fault(2.0, "occlusion")
        rec.observe(2.25, State.PAUSED, OCCL, commanded=False)
        rec.observe(3.0, State.ACTIVE, OK, commanded=True)
        m = rec.finish()["metrics"]
        self.assertAlmostEqual(m["fault_to_diagnosis_s"], 0.25)
        self.assertAlmostEqual(m["fault_to_resume_s"], 1.0)
        self.assertEqual((m["final_state"], m["final_diagnosis"]), ("ACTIVE", "ok"))

    def test_no_fault_timings_none(self):
        m = RunRecorder(CONTRACT, "s").finish()["metrics"]
        self.assertIsNone(m["fault_to_diagnosis_s"])
        self.assertIsNone(m["final_state"])

    def test_save_roundtrip(self):
        rec = RunRecorder(CONTRACT, "s")
        cal = calibration()
        rec.set_calibration(cal, evaluate_calibration(CONTRACT, cal))
        rec.mark_fault(1.0, "camera")
        with tempfile.TemporaryDirectory() as tmp:
            path = rec.save(Path(tmp))
            data = json.loads(path.read_text())
        self.assertEqual(data["schema"], "framesafe.run/1")
        self.assertEqual(data["contract_version"], CONTRACT.version)
        self.assertEqual(data["injected_fault"]["label"], "camera")
        self.assertEqual(data["calibration"]["verdict"]["diagnosis"], "ok")


if __name__ == "__main__":
    unittest.main()


class TelemetryTests(unittest.TestCase):
    def test_sample_records_tick_and_verdict(self):
        from framesafe.gate import evaluate_tick
        from tests.test_gate import tick
        rec = RunRecorder(CONTRACT, "s")
        t = tick()
        verdict = evaluate_tick(CONTRACT, calibration(), t, None)
        rec.sample(t, State.ACTIVE, verdict)
        rec.sample(t, State.ACTIVE, verdict)
        data = rec.finish()
        self.assertEqual(len(data["telemetry"]), 2)
        row = data["telemetry"][0]
        self.assertEqual(row["state"], "ACTIVE")
        self.assertEqual(row["diagnosis"], "ok")
        self.assertEqual(row["clusters"]["tool"]["visible_count"], 4)
        self.assertEqual(len(row["tool_fk_world"]), 3)
        self.assertIn("tool_agreement_m", row["checks"])

    def test_wall_start_recorded(self):
        self.assertGreater(RunRecorder(CONTRACT, "s").finish()["wall_start_ns"], 0)


class NonFiniteTests(unittest.TestCase):
    def test_nan_saved_as_null(self):
        from framesafe.gate import Check
        rec = RunRecorder(CONTRACT, "s")
        cal = calibration(heldout=float("inf"))
        rec.set_calibration(cal, Verdict("pause", "heldout_error", [Check("heldout_max_m", False, float("inf"), 0.003)]))
        rec.observe(1.0, State.PAUSED, Verdict("pause", "poor_fit", [Check("tool_rms_m", False, float("nan"), 0.001)]), False)
        with tempfile.TemporaryDirectory() as tmp:
            data = json.loads(rec.save(Path(tmp)).read_text())
        self.assertIsNone(data["calibration"]["heldout_max_m"])
