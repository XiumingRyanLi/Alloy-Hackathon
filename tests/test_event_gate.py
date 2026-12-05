"""Event-gated adaptation tests; all motion and evidence are simulated."""

import json
import unittest
from types import SimpleNamespace

from framesafe_learning.event_gate import (
    EventEvidence, GateAction, GatedRecoveryController, decide,
)
from framesafe_learning.gated_adaptation import (
    EVENTS, EXPECTED_ACTION, event_evidence, evaluate_gate,
)
from framesafe_learning.supervisor import (
    ALLOY_MCP_SERVER, OpenAIRecoverySupervisor, build_alloy_investigation_prompt,
    fail_closed_recommendation, validate_alloy_context,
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

    def test_alloy_prompt_is_read_only_and_contains_provenance(self):
        prompt = build_alloy_investigation_prompt({
            "mission_ids": ["mission-1"],
            "signals": {"transform_residual_mm": 8.0},
        })
        self.assertIn("mission-1", prompt)
        self.assertIn("Read-only investigation", prompt)
        self.assertIn("Do not create or update", prompt)

    def test_alloy_output_is_injected_into_structured_openai_decision(self):
        class Responses:
            def __init__(self):
                self.create_kwargs = None
                self.parse_kwargs = None

            def create(self, **kwargs):
                self.create_kwargs = kwargs
                alloy_output = json.dumps({
                    "mission_ids": ["test-mission-1"],
                    "finding": "camera residual increased to 8 mm",
                    "signals": ["transform_residual_mm"],
                    "time_window_s": [12.0, 14.0],
                })
                return SimpleNamespace(output=[SimpleNamespace(
                    type="mcp_call", name="alloy_request", error=None,
                    output=alloy_output,
                )])

            def parse(self, **kwargs):
                self.parse_kwargs = kwargs
                schema = kwargs["text_format"]
                parsed = schema(diagnosis="camera shift", confidence=.9,
                                action="run_fixed_fallback",
                                reason="fixed recovery outperformed PPO",
                                evidence=[{
                                    "mission_id": "test-mission-1",
                                    "time_window_s": [12.0, 14.0],
                                    "signals": ["transform_residual_mm"],
                                    "finding": "camera residual increased to 8 mm",
                                }], missing_evidence=[])
                return SimpleNamespace(output_parsed=parsed)

        responses = Responses()
        client = SimpleNamespace(responses=responses)
        result = OpenAIRecoverySupervisor(
            model="test-model", client=client, alloy_authorization="test-oauth-token"
        ).recommend({
            "mission_ids": ["test-mission-1"],
            "signals": {"transform_residual_mm": 8.0, "reference_shift_mm": 0.0},
        })
        self.assertEqual(result.action, "run_fixed_fallback")
        self.assertEqual(result.model, "test-model")
        self.assertTrue(result.alloy_prompt_used)
        self.assertEqual(result.alloy_tool_call_count, 1)
        tool = responses.create_kwargs["tools"][0]
        self.assertEqual(tool["server_url"], ALLOY_MCP_SERVER)
        self.assertEqual(tool["allowed_tools"], ["alloy_request"])
        self.assertNotIn("test-oauth-token", json.dumps(responses.parse_kwargs["input"]))
        injected = responses.parse_kwargs["input"][1]["content"]
        self.assertIn("camera residual increased", injected)

    def test_missing_alloy_prompt_stage_cannot_recommend_recovery(self):
        class Responses:
            def create(self, **kwargs):
                return SimpleNamespace(output=[])

        client = SimpleNamespace(responses=Responses())
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            OpenAIRecoverySupervisor(
                model="test-model", client=client,
                alloy_authorization="test-oauth-token",
            ).recommend({
                "mission_ids": ["test-mission-1"],
                "signals": {"transform_residual_mm": 8.0},
            })

    def test_api_failure_recommendation_remains_paused(self):
        result = fail_closed_recommendation("timeout")
        self.assertEqual(result.action, "remain_paused")
        self.assertEqual(result.confidence, 0.0)


if __name__ == "__main__":
    unittest.main()
