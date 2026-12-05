"""Workflow state machine: only ACTIVE may act; latches and transient pauses."""

import unittest

import numpy as np

from framesafe.contract import load_contract
from framesafe.state import State, Workflow
from tests.test_gate import REF, TOOL, calibration, reading, tick

CONTRACT = load_contract()


class Clock:
    def __init__(self):
        self.t = 1.0

    def tick(self, **kw):
        self.t += 0.02
        tool = kw.pop("tool", None)
        if tool is None and kw.get("tool_sensor", TOOL) is not None:
            tool = reading(kw.get("tool_sensor", TOOL), t=self.t)
        return tick(now=self.t, tool=tool, **kw)


def active():
    wf, clock = Workflow(CONTRACT), Clock()
    wf.start_calibration(0.0)
    wf.calibration_result(calibration(), 0.5)
    wf.tick(clock.tick())
    return wf, clock


class StateTests(unittest.TestCase):
    def test_happy_path(self):
        wf = Workflow(CONTRACT)
        self.assertIs(wf.state, State.UNCONFIGURED)
        self.assertTrue(wf.start_calibration(0.0))
        self.assertIs(wf.state, State.TESTING)
        wf.calibration_result(calibration(), 0.5)
        self.assertIs(wf.state, State.APPROVED)
        self.assertFalse(wf.may_act)
        wf.tick(Clock().tick())
        self.assertIs(wf.state, State.ACTIVE)
        self.assertTrue(wf.may_act)

    def test_failed_calibration_pauses(self):
        wf = Workflow(CONTRACT)
        wf.start_calibration(0.0)
        verdict = wf.calibration_result(calibration(scale=0.001), 0.5)
        self.assertEqual(verdict.diagnosis, "units_mismatch")
        self.assertIs(wf.state, State.PAUSED)
        self.assertIsNone(wf.calibration)

    def test_ticks_ignored_while_testing(self):
        wf = Workflow(CONTRACT)
        wf.start_calibration(0.0)
        wf.tick(Clock().tick())
        self.assertIs(wf.state, State.TESTING)

    def test_occlusion_then_resume(self):
        wf, clock = active()
        wf.tick(clock.tick(tool_sensor=None, tool=reading(tracked=False, t=clock.t)))
        self.assertIs(wf.state, State.PAUSED)
        self.assertFalse(wf.may_act)
        wf.tick(clock.tick())
        self.assertIs(wf.state, State.ACTIVE)

    def test_frame_error_while_paused_blocks_resume(self):
        wf, clock = active()
        wf.tick(clock.tick(tool_sensor=None, tool=reading(tracked=False, t=clock.t)))
        wf.tick(clock.tick(tool_sensor=TOOL * (1, -1, 1)))
        wf.tick(clock.tick())
        self.assertIs(wf.state, State.PAUSED)

    def test_reference_hidden_then_visible_resumes(self):
        wf, clock = active()
        wf.tick(clock.tick(ref=reading(tracked=False)))
        self.assertIs(wf.state, State.PAUSED)
        wf.tick(clock.tick())
        self.assertIs(wf.state, State.ACTIVE)

    def test_reference_moved_latches(self):
        wf, clock = active()
        wf.tick(clock.tick(ref=reading(REF + (0.03, 0, 0))))
        self.assertIs(wf.state, State.PAUSED)
        wf.tick(clock.tick())
        self.assertIs(wf.state, State.PAUSED)
        self.assertFalse(wf.start_calibration(2.0))
        wf.reset(3.0)
        self.assertIs(wf.state, State.UNCONFIGURED)
        self.assertTrue(wf.start_calibration(3.1))

    def test_camera_moved_needs_revalidation(self):
        wf, clock = active()
        shift = np.array((0.05, 0, 0))
        wf.tick(clock.tick(tool_sensor=TOOL + shift, ref=reading(REF + shift)))
        self.assertIs(wf.state, State.REVALIDATE)
        self.assertIsNone(wf.calibration)
        wf.tick(clock.tick())
        self.assertIs(wf.state, State.REVALIDATE)
        self.assertTrue(wf.start_calibration(2.0))
        wf.calibration_result(calibration(), 2.5)
        wf.tick(clock.tick())
        self.assertIs(wf.state, State.ACTIVE)

    def test_transitions_logged(self):
        wf, _ = active()
        self.assertEqual([(t["from"], t["to"]) for t in wf.transitions],
                         [("UNCONFIGURED", "TESTING"), ("TESTING", "APPROVED"), ("APPROVED", "ACTIVE")])
        self.assertIn("diagnosis", wf.transitions[-1])


if __name__ == "__main__":
    unittest.main()
