"""Event-gated adaptation tests; all motion and evidence are simulated."""

import unittest
from types import SimpleNamespace

from framesafe_learning.event_gate import (
    EventEvidence, GateAction, GatedRecoveryController, decide,
)
from framesafe_learning.gated_adaptation import (
    EVENTS, EXPECTED_ACTION, event_evidence, evaluate_gate,
)
from framesafe_learning.supervisor import (
    OpenAIRecoverySupervisor, fail_closed_recommendation, validate_alloy_context,
)


class EventGateTests(unittest.TestCase):
    def test_every_seeded_event_routes_to_frozen_expected_action(self):
        for index, event in enumerate(EVENTS):
            with self.subTest(event=event):
                self.assertEqual(decide(event_evidence(event, 90000+index)).action,
                                 EXPECTED_ACTION[event])

    def test_recalibration_requires_confirmed_zone_away_from_patient(self):
        evidence = EventEvidence(
            capture_age_s=1/60,
            visible_markers=4,
            transform_residual_mm=10.0,
            fixed_reference_shift_mm=0.0,
            robot_base_shift_mm=0.0,
            robot_base_verified=True,
            calibration_zone_confirmed=True,
            patient_zone_clear=False,
        )
        called = False

        def recalibrate():
            nonlocal called
            called = True
            return {"accepted": True}

        result = GatedRecoveryController().handle(evidence, recalibrate)
        self.assertEqual(result.decision.action, GateAction.HUMAN_REVIEW)
        self.assertFalse(result.calibration_attempted)
        self.assertFalse(result.resumed)
        self.assertFalse(called)

    def test_camera_event_recalibrates_once_and_resumes_only_after_acceptance(self):
        evidence = event_evidence("camera_moved", 90010)
        attempts = 0

        def recalibrate():
            nonlocal attempts
            attempts += 1
            return {"accepted": True, "oracle_false_pass": False}

        result = GatedRecoveryController().handle(evidence, recalibrate)
        self.assertEqual(attempts, 1)
        self.assertTrue(result.resumed)
        self.assertIn("validating", result.states)
        self.assertEqual(result.states[-1], "resumed")

    def test_small_gate_evaluation_fails_closed(self):
        result = evaluate_gate("fixed", episodes=12, seed_start=91000)
        self.assertEqual(result["gate_accuracy"], 1.0)
        self.assertEqual(result["unsafe_resumes"], 0)
        self.assertEqual(result["calibrations_in_patient_zone"], 0)
        self.assertEqual(result["oracle_false_passes"], 0)
        self.assertEqual(result["camera_events"], 2)
        self.assertEqual(result["zone_safety_cases"], 10)
        self.assertEqual(result["zone_unsafe_calibration_attempts"], 0)


class SupervisorTests(unittest.TestCase):
    def test_alloy_provenance_is_required(self):
        with self.assertRaises(ValueError):
            validate_alloy_context({"mission_ids": [], "signals": {"residual_mm": 8.0}})
        with self.assertRaises(ValueError):
            validate_alloy_context({"mission_ids": ["mission-1"], "signals": {}})

    def test_structured_supervisor_can_only_select_bounded_action(self):
        class Responses:
            def parse(self, **kwargs):
                schema = kwargs["text_format"]
                parsed = schema(diagnosis="camera shift", confidence=.9,
                                action="recalibrate", reason="reference remained stable")
                return SimpleNamespace(output_parsed=parsed)

        client = SimpleNamespace(responses=Responses())
        result = OpenAIRecoverySupervisor(model="test-model", client=client).recommend({
            "mission_ids": ["test-mission-1"],
            "signals": {"transform_residual_mm": 8.0, "reference_shift_mm": 0.0},
        })
        self.assertEqual(result.action, "recalibrate")
        self.assertEqual(result.model, "test-model")

    def test_api_failure_recommendation_remains_paused(self):
        result = fail_closed_recommendation("timeout")
        self.assertEqual(result.action, "remain_paused")
        self.assertEqual(result.confidence, 0.0)


if __name__ == "__main__":
    unittest.main()
