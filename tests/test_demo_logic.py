"""CalibrationDemo decisions that can be checked without a Menagerie scene."""

import types
import unittest

import numpy as np

from framesafe.contract import load_contract
from framesafe.state import State, Workflow
from framesafe_sim.calibration import CalibrationDemo
from framesafe_sim.tracker import TrackerObservation


def frame(t, translation):
    return TrackerObservation(t, np.ones(4, bool), np.zeros((4, 3)), np.eye(3), np.array(translation, float), 0.0002)


class DemoLogicTests(unittest.TestCase):
    def test_gate_uses_fk_captured_with_the_tracker_sample(self):
        demo = types.SimpleNamespace(
            running=False, scale=1.0, recorder=None, status="", verdict=None, approved=False,
            data=types.SimpleNamespace(time=1.01, site_xpos=np.array([[9.0, 9.0, 9.0]])), tool=0,
            fk_at_sample=np.array((0.1, 0.2, 0.5)),
            tracker_frames={"tool": frame(1.0, (0.1, 0.2, 0.5)), "base_reference": frame(1.0, (0.3, 0, 0))},
            workflow=Workflow(load_contract()))
        demo.observation = lambda: (np.array((0.1, 0.2, 0.5)), None)
        seen = []
        demo.workflow.tick = lambda tick: seen.append(tick) or types.SimpleNamespace(failed=[], diagnosis="ok")
        CalibrationDemo.gate_tick(demo)
        np.testing.assert_allclose(seen[0].tool_fk_world, (0.1, 0.2, 0.5))

    def test_recalibrate_while_probing_does_not_stick_in_testing(self):
        wf = Workflow(load_contract())
        wf.start_calibration(0.0)
        demo = types.SimpleNamespace(running=True, motion_duration=1.0, workflow=wf, recorder=None,
                                     data=types.SimpleNamespace(time=1.0))
        demo.abort_calibration = types.MethodType(CalibrationDemo.abort_calibration, demo)
        demo.begin = lambda: None  # tool hidden: begin refuses, as in the demo
        CalibrationDemo.action(demo, "calibrate")
        self.assertIsNot(wf.state, State.TESTING)


if __name__ == "__main__":
    unittest.main()
