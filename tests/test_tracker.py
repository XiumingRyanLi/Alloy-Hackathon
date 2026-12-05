"""Physical occlusion and rigid-pose tests, run with python -m unittest discover -s tests."""

import unittest
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from framesafe_sim.tracker import OpticalTracker, PATTERN, MARKER_NAMES, kabsch


def scene(blockers=0, own_body_blocker=False):
    bodies = []
    for name, prefix, x in (("tool", "optical", 0), ("target", "target", .3),
                             ("base_reference", "base_reference", -.3)):
        pieces = []
        for colour, p in zip(MARKER_NAMES, PATTERN):
            pos = " ".join(map(str, p))
            pieces.append(f'<geom name="{prefix}_bead_{colour}" type="sphere" pos="{pos}" size=".009" group="5"/>')
            pieces.append(f'<site name="{prefix}_marker_{colour}" pos="{pos}"/>')
        if own_body_blocker and name == "tool":
            pieces.append('<geom type="box" pos="0 0 -.5" size=".25 .25 .01"/>')
        bodies.append(f'<body name="{name}" pos="{x} 0 1">'+"".join(pieces)+'</body>')
    for i in range(blockers):
        # On the lens-to-bead ray, halfway between the optical origin and one bead.
        point = (np.array((0, 0, .03))+PATTERN[i]+(0, 0, 1))/2
        bodies.append(f'<geom type="sphere" pos="{" ".join(map(str, point))}" size=".009"/>')
    xml = '<mujoco><worldbody><body name="tracking_camera"><body name="d435i"/></body>'+"".join(bodies)+'</worldbody></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return OpticalTracker(model, data, noise_m=0)


class TrackerTests(unittest.TestCase):
    def test_exact_rigid_fit_with_three_identified_markers(self):
        expected = Rotation.from_euler("xyz", (.3, -.4, .8)).as_matrix()
        translation = np.array((.2, -.1, 1.5))
        indices = [0, 2, 3]
        r, t, rms = kabsch(PATTERN[indices], PATTERN[indices] @ expected.T+translation)
        np.testing.assert_allclose(r, expected, atol=1e-12)
        np.testing.assert_allclose(t, translation, atol=1e-12)
        self.assertLess(rms, 1e-12)
        self.assertAlmostEqual(np.linalg.det(r), 1.0)

    def test_four_visible(self):
        tracker = scene()
        for name in tracker.clusters:
            frame = tracker.sample(name)
            self.assertTrue(frame.tracked)
            self.assertEqual(frame.visible.sum(), 4)
            self.assertLess(frame.rms_m, 1e-12)

    def test_three_visible_keeps_pose(self):
        frame = scene(blockers=1).sample("tool")
        self.assertEqual(frame.visible.sum(), 3)
        self.assertTrue(frame.tracked)
        np.testing.assert_allclose(frame.translation, (0, 0, 1), atol=1e-12)

    def test_two_visible_returns_missing(self):
        frame = scene(blockers=2).sample("tool")
        self.assertEqual(frame.visible.sum(), 2)
        self.assertFalse(frame.tracked)
        self.assertIsNone(frame.rms_m)
        self.assertIsNone(frame.evidence()["position_camera_m"])

    def test_another_geom_on_same_body_can_occlude(self):
        frame = scene(own_body_blocker=True).sample("tool")
        self.assertFalse(frame.tracked)
        self.assertEqual(frame.visible.sum(), 0)


if __name__ == "__main__":
    unittest.main()
