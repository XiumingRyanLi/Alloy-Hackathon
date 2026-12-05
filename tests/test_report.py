"""OpenAI operator report: evidence-only prompt, validated against the gate."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from framesafe.report import evidence_summary, generate_report, validate_report, write_report
from tests.test_mcap_export import run_record


def paused_record():
    record = run_record()
    record["timeline"].append({"time_s": 1.2, "state": "REVALIDATE", "action": "revalidate",
                               "diagnosis": "camera_moved",
                               "failed_checks": ["tool_agreement_m", "reference_shift_m"]})
    record["telemetry"].append(dict(record["telemetry"][-1], time_s=1.2, state="REVALIDATE",
                                    action="revalidate", diagnosis="camera_moved",
                                    checks={"tool_agreement_m": {"passed": False, "value": 0.04, "limit": 0.005},
                                            "reference_shift_m": {"passed": False, "value": 0.05, "limit": 0.005},
                                            "reference_explains_error_m": {"passed": True, "value": 0.001, "limit": 0.005}}))
    record["metrics"].update(final_state="REVALIDATE", final_diagnosis="camera_moved")
    return record


def good_report():
    return {"summary": "Camera moved after calibration.", "diagnosis": "camera_moved",
            "evidence": [{"check": "reference_shift_m", "value": 0.05, "limit": 0.005, "why": "reference moved"}],
            "recommended_action": "revalidate",
            "regression_test": {"name": "camera bump", "fault": "camera",
                                "expected_state": "REVALIDATE", "expected_diagnosis": "camera_moved"},
            "operator_note": "Rerun calibration."}


class FakeClient:
    def __init__(self, payload):
        self.payload, self.kwargs = payload, None
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(output_text=json.dumps(self.payload))


class ReportTests(unittest.TestCase):
    def test_summary_hides_ground_truth(self):
        summary = evidence_summary(paused_record())
        self.assertNotIn("injected_fault", json.dumps(summary))
        self.assertEqual(summary["final_diagnosis"], "camera_moved")
        self.assertIn("reference_shift_m", summary["decisive_checks"])

    def test_validate_accepts_matching_report(self):
        self.assertEqual(validate_report(good_report(), evidence_summary(paused_record())), [])

    def test_validate_rejects_other_diagnosis_and_unknown_check(self):
        bad = dict(good_report(), diagnosis="units_mismatch",
                   evidence=[{"check": "made_up", "value": 1, "limit": 0, "why": "x"}])
        problems = validate_report(bad, evidence_summary(paused_record()))
        self.assertTrue(any("diagnosis" in p for p in problems))
        self.assertTrue(any("made_up" in p for p in problems))

    def test_validate_rejects_action_contradicting_gate(self):
        bad = dict(good_report(), recommended_action="follow")
        problems = validate_report(bad, evidence_summary(paused_record()))
        self.assertTrue(any("action" in p for p in problems))

    def test_validate_rejects_wrong_cited_value(self):
        bad = dict(good_report(), evidence=[{"check": "reference_shift_m", "value": 0.5,
                                            "limit": 0.005, "why": "x"}])
        problems = validate_report(bad, evidence_summary(paused_record()))
        self.assertTrue(any("value" in p for p in problems))

    def test_openai_failure_falls_back_to_template(self):
        class Broken:
            responses = SimpleNamespace(create=lambda **k: (_ for _ in ()).throw(RuntimeError("network down")))
        report = generate_report(paused_record(), client=Broken(), model="m")
        self.assertEqual(report["source"], "template")
        self.assertTrue(any("network down" in p for p in report["problems"]))

    def test_openai_report_validated(self):
        client = FakeClient(good_report())
        report = generate_report(paused_record(), client=client, model="test-model")
        self.assertEqual(report["source"], "openai:test-model")
        self.assertTrue(report["validated"])
        self.assertEqual(client.kwargs["text"]["format"]["type"], "json_schema")
        prompt = json.dumps(client.kwargs["input"])
        self.assertNotIn("injected_fault", prompt)
        self.assertNotIn("fault_injected", prompt)

    def test_template_without_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            report = generate_report(paused_record())
        self.assertEqual(report["source"], "template")
        self.assertEqual(report["diagnosis"], "camera_moved")
        self.assertTrue(report["validated"])

    def test_write_report_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run_record.json").write_text(json.dumps(paused_record()))
            with mock.patch.dict(os.environ, {}, clear=True):
                write_report(folder)
            self.assertTrue((folder / "report.json").exists())
            # Alloy Storage rejects .md uploads, so the readable copy sits beside the folder.
            self.assertFalse((folder / "report.md").exists())
            self.assertIn("camera_moved", folder.with_suffix(".md").read_text())


if __name__ == "__main__":
    unittest.main()
