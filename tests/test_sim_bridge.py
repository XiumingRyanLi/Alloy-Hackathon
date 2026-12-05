"""Conversion from simulated tracker observations to gate readings."""

import unittest

import numpy as np

from framesafe_sim.calibration import reading_from_observation
from framesafe_sim.tracker import TrackerObservation


def observation(tracked=True):
    visible = np.array((True, True, False, True)) if tracked else np.array((True, False, False, False))
    return TrackerObservation(2.5, visible, np.zeros((4, 3)),
                              np.eye(3) if tracked else None,
                              np.array((0.1, 0.2, 0.3)) if tracked else None,
                              0.0004 if tracked else None)


class BridgeTests(unittest.TestCase):
    def test_scale_multiplies_translation(self):
        r = reading_from_observation(observation(), 1000.0)
        np.testing.assert_allclose(r.translation, (100, 200, 300))
        self.assertEqual(r.visible_count, 3)
        self.assertEqual(r.timestamp_s, 2.5)
        self.assertTrue(r.tracked)

    def test_untracked(self):
        r = reading_from_observation(observation(False), 1.0)
        self.assertFalse(r.tracked)
        self.assertIsNone(r.translation)
        self.assertEqual(r.visible_count, 1)


if __name__ == "__main__":
    unittest.main()
