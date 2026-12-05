"""Probe-selection policies: the learned one and the baselines it must beat."""

from __future__ import annotations

import numpy as np

from .env import VALIDATE, CalibrationEnv

MAX_DECISIONS = 40
# Learned policy parameters: 4 weights on per-direction features + direction bias,
# then 4 weights on shared features + validate bias.
N_PARAMS = 10
ORACLE_LIMIT_M = 0.006  # accepted transform wrong by >6 mm anywhere in a 20 cm cube = false pass
FIXED_ORDER = (0, 1, 2, 3, 4, 5, 0, 2, 4)


class LinearPolicy:
    """Scores each direction from its own features, so it works for any arm and camera."""

    name = "learned"

    def __init__(self, theta):
        self.theta = np.asarray(theta, float)

    def act(self, env: CalibrationEnv) -> int:
        per_action, shared = env.features()
        w, b, v, c = self.theta[:4], self.theta[4], self.theta[5:9], self.theta[9]
        scores = per_action @ w + b
        validate = shared @ v + c
        best = int(np.argmax(scores))
        return VALIDATE if validate > scores[best] else best

    def to_dict(self):
        keys = ("w_gain", "w_loss_rate", "w_achieved", "w_repeats", "b_direction",
                "v_coverage", "v_poses", "v_failed_validations", "v_moves_used", "b_validate")
        return dict(zip(keys, map(float, self.theta)))


class FixedPolicy:
    """The hand-written sweep: ±X, ±Y, ±Z, three more, then validate; repeat."""

    name = "fixed"

    def act(self, env):
        k = len(env.ep.trace) - env.ep.validations
        if env.ep.validations == 0 and k >= len(FIXED_ORDER):
            return VALIDATE
        if env.ep.validations and k % 3 == 0 and env.ep.trace[-1]["action"] != "validate":
            return VALIDATE
        return FIXED_ORDER[k % len(FIXED_ORDER)]


class FixedEarlyPolicy:
    """Strongest simple baseline: the fixed sweep, validating as soon as the evidence rule
    allows (3 tracked poses), then one more probe after each failed validation.
    Added after docs/LEARNING_EXPECTATIONS.md was written."""

    name = "fixed_early"

    def act(self, env):
        from .env import MIN_POSES
        ep = env.ep
        probes = len(ep.trace) - ep.validations
        last_validated = bool(ep.trace) and ep.trace[-1]["action"] == "validate"
        if len(ep.poses) >= MIN_POSES and not last_validated:
            return VALIDATE
        return FIXED_ORDER[probes % len(FIXED_ORDER)]


class InformationGainPolicy:
    """Hand-tuned heuristic: largest predicted coverage gain; validate after 8 probes."""

    name = "information_gain"

    def act(self, env):
        per_action, _ = env.features()
        probes = len(env.ep.trace) - env.ep.validations
        if probes >= 8 and (env.ep.trace[-1]["action"] != "validate" and probes % 3 == 2 or env.ep.validations == 0):
            return VALIDATE
        return int(np.argmax(per_action[:, 0] - 0.01 * per_action[:, 3]))


class JointRandomPolicy:
    """The team's current routine, expressed as probes: random directions, validate after 10."""

    name = "random_sweep"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, env):
        probes = len(env.ep.trace) - env.ep.validations
        if probes >= 10 and env.ep.trace[-1]["action"] != "validate":
            return VALIDATE
        return int(self.rng.integers(6))


def run_episode(env: CalibrationEnv, policy, seed: int):
    ep = env.reset(seed)
    total = 0.0
    for _ in range(MAX_DECISIONS):
        if ep.done:
            break
        total += env.step(policy.act(env))
    if not ep.done:
        ep.done, ep.reason = True, "decision_limit"
    return ep, total


def summarise(rows):
    accepted = [r for r in rows if r["accepted"]]
    return dict(
        episodes=len(rows), accepted=len(accepted),
        acceptance_rate=len(accepted) / max(1, len(rows)),
        mean_moves_success=float(np.mean([r["moves"] for r in accepted])) if accepted else None,
        median_heldout_mm=float(np.median([r["heldout_max_mm"] for r in accepted])) if accepted else None,
        oracle_false_passes=sum(r["oracle_false_pass"] for r in rows),
    )


def row(env, ep, robot):
    return dict(robot=robot, seed=ep.seed, accepted=ep.accepted, reason=ep.reason, moves=ep.moves,
                validations=ep.validations, scale=ep.scale, occluded=ep.occluded,
                points=len(ep.world),
                heldout_max_mm=None if ep.heldout_max_m is None else ep.heldout_max_m * 1000,
                oracle_error_mm=None if ep.oracle_error_m is None else ep.oracle_error_m * 1000,
                oracle_false_pass=bool(ep.accepted and ep.oracle_error_m > ORACLE_LIMIT_M),
                trace=[t["action"] for t in ep.trace])
