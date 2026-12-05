"""The same policy interface must work across declared MuJoCo robot adapters."""

import unittest
from unittest import mock
import numpy as np

try:
    from framesafe_learning.environment import CalibrationEnv, heuristic_action
    from framesafe_learning.robot import RobotAdapter
    LEARNING_AVAILABLE = True
except ImportError:
    LEARNING_AVAILABLE = False


@unittest.skipUnless(LEARNING_AVAILABLE, "Install optional learning dependencies")
class LearningEnvironmentTests(unittest.TestCase):
    def test_robot_independent_shape_and_reproducible_reset(self):
        for robot in ("chain4", "chain5", "chain6", "chain7"):
            env = CalibrationEnv(robots=[robot])
            obs, _ = env.reset(seed=10001)
            again, _ = env.reset(seed=10001)
            self.assertEqual(obs.shape, (45,))
            np.testing.assert_array_equal(obs, again)
            self.assertTrue(env.observation_space.contains(obs))

    def test_common_solver_recovers_axes_and_units_on_unseen_robot(self):
        env = CalibrationEnv(robots=["chain5"], fault_mode="normal")
        env.reset(seed=10001)
        with mock.patch.object(env.robot, "marker_visibility", return_value=np.ones(4, dtype=bool)):
            for _ in range(18):
                _, _, done, truncated, info = env.step(heuristic_action(env))
                if done or truncated:
                    break
        self.assertTrue(info["accepted"])
        self.assertLess(info["held_out_max_mm"], 3)
        self.assertFalse(info["oracle_false_pass"])

    def test_stale_and_moved_reference_do_not_approve(self):
        for fault in ("stale", "reference"):
            env = CalibrationEnv(robots=["chain6"], fault_mode=fault)
            env.reset(seed=10001)
            with mock.patch.object(env.robot, "marker_visibility", return_value=np.ones(4, dtype=bool)):
                for _ in range(18):
                    _, _, done, truncated, info = env.step(heuristic_action(env))
                    if done or truncated:
                        break
            self.assertFalse(info["accepted"])
            self.assertFalse(info["oracle_false_pass"])

    def test_unknown_labels_do_not_change_policy_features(self):
        env = CalibrationEnv(fault_mode="normal")
        env.reset(seed=1)
        before = env.observation()
        env.fault = "a_label_the_policy_must_not_read"
        np.testing.assert_array_equal(env.observation(), before)

    def test_workspace_and_joint_bounds_veto_large_motion(self):
        robot = RobotAdapter("chain6")
        q = robot.data.qpos.copy()
        self.assertFalse(robot.move((1, 0, 0)))
        np.testing.assert_array_equal(robot.data.qpos, q)

    def test_repeated_validation_does_not_fit_on_held_out_poses(self):
        env = CalibrationEnv(fault_mode="normal")
        env.reset(seed=10001)
        samples = len(env.known)
        for _ in range(3):
            _, _, done, _, info = env.step(6)
        self.assertTrue(done)
        self.assertEqual(len(env.known), samples)
        self.assertFalse(info["accepted"])

    def test_reward_profiles_are_explicit_and_sample_bonus_is_dense(self):
        with self.assertRaises(ValueError):
            CalibrationEnv(reward_profile="unknown")
        baseline = CalibrationEnv(robots=["chain5"], fault_mode="normal",
                                  reward_profile="baseline")
        dense = CalibrationEnv(robots=["chain5"], fault_mode="normal",
                               reward_profile="sample_dense")
        baseline.reset(seed=10001)
        dense.reset(seed=10001)
        with mock.patch.object(baseline.robot, "marker_visibility",
                               return_value=np.ones(4, dtype=bool)), \
             mock.patch.object(dense.robot, "marker_visibility",
                               return_value=np.ones(4, dtype=bool)):
            baseline_reward = baseline.step(0)[1]
            dense_reward = dense.step(0)[1]
        self.assertAlmostEqual(dense_reward-baseline_reward, .15)
