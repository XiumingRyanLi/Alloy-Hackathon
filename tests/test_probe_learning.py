import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from framesafe_learn import env as E
from framesafe_learn.policy import FixedPolicy, LinearPolicy, row, run_episode
from framesafe_learn.robots import chain_rig
from framesafe_learn.train import compare, decide

warnings.filterwarnings("ignore", category=RuntimeWarning)


class ProbeLearningTest(unittest.TestCase):
    def setUp(self):
        self.env = E.CalibrationEnv(chain_rig(5, 3))

    def test_probes_move_the_tool_as_commanded(self):
        self.env.reset(5)
        achieved = [self.env._predict(d)[1] for d in E.DIRECTIONS]
        self.assertGreater(np.median(achieved), 0.8)

    def test_one_pose_cannot_be_accepted(self):
        ep = self.env.reset(5)
        self.env.step(E.VALIDATE)
        self.assertFalse(ep.accepted)
        self.assertEqual(ep.reason, "insufficient_coverage")

    def test_fixed_sweep_accepts_with_true_error_under_limit(self):
        episodes = [run_episode(self.env, FixedPolicy(), s)[0] for s in range(10001, 10011)]
        accepted = [e for e in episodes if e.accepted]
        self.assertGreaterEqual(len(accepted), 5)  # failures are cameras that cannot see the tool
        ep = accepted[0]
        self.assertLess(ep.heldout_max_m, E.THRESHOLD_M)
        self.assertLess(ep.oracle_error_m, 0.006)

    def test_millimetre_sensor_scale_is_recovered(self):
        for seed in range(10001, 10040):
            ep, _ = run_episode(self.env, FixedPolicy(), seed)
            if ep.accepted and ep.scale == 1000.0:
                self.assertAlmostEqual(ep.estimate[0], 1e-3, delta=2e-5)
                return
        self.skipTest("no accepted millimetre episode in range")

    def test_policy_features_do_not_depend_on_robot_size(self):
        for dof in (4, 7):
            env = E.CalibrationEnv(chain_rig(dof, 1))
            env.reset(3)
            per_action, shared = env.features()
            self.assertEqual(per_action.shape, (6, 4))
            self.assertEqual(shared.shape, (4,))

    def test_promotion_rule_rejects_oracle_false_pass(self):
        base = dict(robot="r", accepted=True, moves=13, oracle_false_pass=False, heldout_max_mm=1.0)
        rows = {"fixed": [dict(base, seed=s) for s in range(10)],
                "learned": [dict(base, seed=s, moves=6, oracle_false_pass=s == 0) for s in range(10)]}
        checks, promoted = decide(compare(rows))
        self.assertFalse(promoted)
        self.assertFalse(checks["zero_oracle_false_passes"])


if __name__ == "__main__":
    unittest.main()
