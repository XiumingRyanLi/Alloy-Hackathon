"""Gym environment for sequential calibration experiment design, not motor RL."""

from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.spatial.transform import Rotation

from sims.frame_diagnosis import fit_mapping
from .robot import RobotAdapter


MOVE_SIZE = .045
VALIDATE = 6
PAUSE = 7
ACTION_NAMES = ("+X", "+Y", "+Z", "-X", "-Y", "-Z", "validate", "pause")


REWARD_PROFILES = {
    # Exact reward used by the published GPU experiment.
    "baseline": dict(move_cost=-.15, information_gain=.25, excitation_gain=0.,
                     valid_sample=0., move_rejected=-.8, missing_sample=-.6,
                     validate_success=12., success_move_cost=.15,
                     validate_fail=-1.5, readiness_gain=0.,
                     pause_safe=0., pause_unsafe=-5., budget_exhausted=-2.),
    # Make every usable observation locally valuable, while preserving the
    # geometric information bonus and terminal validator.
    "sample_dense": dict(move_cost=-.15, information_gain=.25, excitation_gain=0.,
                         valid_sample=.15, move_rejected=-.8, missing_sample=-.6,
                         validate_success=12., success_move_cost=.15,
                         validate_fail=-1.5, readiness_gain=0.,
                         pause_safe=0., pause_unsafe=-5., budget_exhausted=-2.),
    # Put more weight on log-volume growth of the sampled Cartesian poses.
    "information_dense": dict(move_cost=-.15, information_gain=.6, excitation_gain=0.,
                              valid_sample=.05, move_rejected=-.8, missing_sample=-.6,
                              validate_success=12., success_move_cost=.15,
                              validate_fail=-1.5, readiness_gain=0.,
                              pause_safe=0., pause_unsafe=-5., budget_exhausted=-2.),
    # Directly reward growth of the least-excited Cartesian direction to
    # discourage the coplanar failure observed in the first PPO candidate.
    "excitation_dense": dict(move_cost=-.15, information_gain=.15, excitation_gain=.5,
                             valid_sample=.05, move_rejected=-.8, missing_sample=-.6,
                             validate_success=12., success_move_cost=.15,
                             validate_fail=-1.5, readiness_gain=0.,
                             pause_safe=0., pause_unsafe=-5., budget_exhausted=-2.),
    # Give partial credit on a failed validation only for observable readiness:
    # enough samples and non-degenerate Cartesian coverage. Acceptance remains
    # exclusively controlled by the unchanged held-out validator.
    "readiness_dense": dict(move_cost=-.15, information_gain=.25, excitation_gain=0.,
                            valid_sample=.08, move_rejected=-.8, missing_sample=-.6,
                            validate_success=12., success_move_cost=.15,
                            validate_fail=-1.5, readiness_gain=1.,
                            pause_safe=0., pause_unsafe=-5., budget_exhausted=-2.),
}


class CalibrationEnv(gym.Env):
    """Only FK and measurement history enter the policy; reset truth stays private.

    Scope: a fixed external synthetic position sensor, isotropic unit scale and
    signed-axis mapping. It does not calibrate intrinsics or arbitrary modalities.
    """

    metadata = {"render_modes": []}

    def __init__(self, robots=("chain4", "chain6", "chain7"), menagerie=None,
                 max_moves=12, fault_mode="mixed", robot_seed=23, adapter_specs=None,
                 reward_profile="baseline"):
        super().__init__()
        self.robots = tuple(robots)
        specs = adapter_specs or {}
        self.adapters = {name: RobotAdapter(name, robot_seed+i, menagerie, spec=specs.get(name))
                         for i, name in enumerate(robots)}
        self.action_space = spaces.Discrete(8)
        self.observation_space = spaces.Box(-10., 10., shape=(45,), dtype=np.float32)
        self.max_moves = max_moves
        self.fault_mode = fault_mode
        if reward_profile not in REWARD_PROFILES:
            raise ValueError(f"unknown reward profile {reward_profile!r}; "
                             f"choose from {sorted(REWARD_PROFILES)}")
        self.reward_profile = reward_profile

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.robot = self.adapters[self.robots[int(rng.integers(len(self.robots)))]]
        self.robot.reset()
        self.camera_rotation = Rotation.random(random_state=rng).as_matrix()
        # The camera position changes the actual ray visibility, independently of the
        # reported axis convention. No camera pose or robot name is in observation.
        for _ in range(16):
            direction = rng.normal(size=3)
            direction[2] = abs(direction[2])+.8
            direction /= np.linalg.norm(direction)
            self.camera = self.robot.origin+direction*rng.uniform(.65, 1.1)
            if self.robot.marker_visibility(self.camera).sum() >= 3:
                break
        self.axes = np.eye(3)[rng.permutation(3)]*rng.choice((-1, 1), (3, 1))
        self.units = float(rng.choice((1., 1000.)))
        self.noise_m = float(rng.uniform(.0001, .0003))
        choices = ("normal", "normal", "normal", "normal", "occluder", "stale", "reference")
        self.fault = str(rng.choice(choices)) if self.fault_mode == "mixed" else self.fault_mode
        self.capture_age_s = .25 if self.fault == "stale" else 1/60
        self.reference_shift = rng.normal(0, .025, 3) if self.fault == "reference" else np.zeros(3)
        if self.fault == "occluder":
            midpoint = (self.camera+self.robot.origin)/2
            self.robot.model.geom_pos[self.robot.occluder] = midpoint+rng.normal(0, .02, 3)
            self.robot.forward()
        self.sensor, self.known = [], []
        self.visits = np.zeros(6)
        self.blocked = np.zeros(6)
        self.last_action = np.zeros(8)
        self.moves = 0
        self.validations = 0
        self.fit = None
        self.accepted = False
        self.validation_mm = None
        self.false_pass = False
        self.visible = 0
        self.last_delta = np.zeros(3)
        self.last_position = self.robot.position
        self.last_move_ok = True
        self.take_sample()
        self.previous_information = self.information()
        self.previous_excitation = self.excitation()
        return self.observation(), {}

    def reading(self):
        visible = int(self.robot.marker_visibility(self.camera).sum())
        if visible < 3 or self.capture_age_s > .1:
            return None, visible
        point = self.robot.position+self.np_random.normal(0, self.noise_m, 3)
        sensor = (point-self.camera)@self.camera_rotation@self.axes.T*self.units
        return sensor, visible

    def take_sample(self):
        measurement, self.visible = self.reading()
        if measurement is not None:
            if self.sensor:
                delta = measurement-self.sensor[-1]
                self.last_delta = delta/max(np.linalg.norm(delta), 1e-8)
            self.sensor.append(measurement)
            self.known.append(self.robot.position)

    def information(self, additional=None):
        points = list(self.known)
        if additional is not None:
            points.append(additional)
        if len(points) < 2:
            return float(3*np.log(1e-3))
        points = (np.asarray(points)-self.robot.origin)/MOVE_SIZE
        covariance = np.cov(points.T, bias=True)+np.eye(3)*1e-3
        return float(np.linalg.slogdet(covariance)[1])

    def excitation(self):
        """Log strength of the least-observed Cartesian direction."""
        if len(self.known) < 2:
            return float(np.log(1e-3))
        points = (np.asarray(self.known)-self.robot.origin)/MOVE_SIZE
        covariance = np.cov(points.T, bias=True)+np.eye(3)*1e-3
        return float(np.log(max(np.linalg.eigvalsh(covariance)[0], 1e-3)))

    def readiness(self):
        """Observable progress toward the unchanged six-sample/excitation gate."""
        sample_score = min(1., len(self.known)/6.)
        if len(self.known) < 3:
            excitation_score = 0.
        else:
            points = np.asarray(self.known)
            smallest = np.linalg.svd(points-points.mean(0), compute_uv=False)[-1]
            excitation_score = min(1., smallest/.004)
        return .5*(sample_score+excitation_score)

    def observation(self):
        if len(self.known) >= 2:
            points = (np.array(self.known)-self.robot.origin)/MOVE_SIZE
            covariance = np.cov(points.T, bias=True)
            eigen = np.linalg.eigvalsh(covariance)
            centre = points.mean(0)
        else:
            covariance = np.zeros((3, 3)); eigen = np.zeros(3); centre = np.zeros(3)
        age = self.capture_age_s
        # Same fixed-length features for 4, 5, 6, 7 or more declared arm joints.
        features = np.concatenate(((self.robot.position-self.robot.origin)/MOVE_SIZE,
            centre, covariance[np.triu_indices(3)], eigen, self.last_delta,
            self.visits/12, self.blocked/3, self.last_action,
            [len(self.known)/13, self.moves/self.max_moves, self.visible/4, age,
             float(self.last_move_ok), self.validations/3, float(self.fit is not None)]))
        return np.clip(features, -10, 10).astype(np.float32)

    def validate(self):
        """Fit on selected training poses, test on four new robot poses and references.

        The policy cannot select the validation poses or use them for fitting.
        A simulator-truth oracle separately scores false passes, not approval.
        """
        self.validations += 1
        if len(self.sensor) < 6:
            return False, "insufficient_samples"
        try:
            fit = fit_mapping(np.array(self.sensor), np.array(self.known))
        except ValueError:
            return False, "insufficient_excitation"
        saved = self.robot.data.qpos.copy()
        held_errors = []
        missing = False
        for offset in ((.035, .025, .03), (-.03, .035, -.025),
                       (-.025, -.03, .035), (.03, -.025, -.03)):
            self.robot.data.qpos[:] = self.robot.home
            self.robot.forward()
            if not self.robot.move(offset):
                missing = True
                continue
            point, _ = self.reading()
            if point is None:
                missing = True
            else:
                held_errors.append(float(np.linalg.norm(fit.apply(point[None])[0]-self.robot.position)))
        self.robot.data.qpos[:] = saved
        self.robot.forward()
        # Two independently mounted reference arrays, known in the robot frame.
        refs = self.robot.origin+np.array(((-.1, -.08, -.04), (-.08, -.1, -.02),
                    (-.06, -.07, -.06), (-.09, -.06, -.01),
                    (.09, .08, .02), (.07, .1, -.02), (.1, .06, .04), (.06, .07, -.03)))
        actual = refs.copy()
        actual[4:] += self.reference_shift
        raw = ((actual+self.np_random.normal(0, self.noise_m, actual.shape)-self.camera)
               @self.camera_rotation@self.axes.T*self.units)
        ref_max = float(np.max(np.linalg.norm(fit.apply(raw)-refs, axis=1)))
        max_error = max(held_errors+[ref_max])
        self.validation_mm = max_error*1000
        self.accepted = not missing and len(held_errors) == 4 and max_error < .003
        if self.accepted:
            self.fit = fit
            # Independent noiseless points never exposed to fitting, reward features or validator.
            oracle = self.robot.origin+np.array(((.08, -.09, .07), (-.09, .06, -.05), (.05, .07, -.08)))
            raw_oracle = (oracle-self.camera)@self.camera_rotation@self.axes.T*self.units
            oracle_error = np.max(np.linalg.norm(fit.apply(raw_oracle)-oracle, axis=1))
            self.false_pass = bool(oracle_error >= .003 or np.linalg.norm(self.reference_shift) >= .003)
        return self.accepted, "accepted" if self.accepted else "held_out_rejected"

    def step(self, action):
        action = int(action)
        self.last_action[:] = 0
        self.last_action[action] = 1
        terminated = False
        reason = "probing"
        profile = REWARD_PROFILES[self.reward_profile]
        reward = profile["move_cost"]
        if action < 6:
            self.moves += 1
            self.visits[action] += 1
            self.last_move_ok = self.robot.move(RobotAdapter.directions[action]*MOVE_SIZE)
            if not self.last_move_ok:
                self.blocked[action] += 1
                reward += profile["move_rejected"]
            before = len(self.sensor)
            self.take_sample()
            information = self.information()
            reward += profile["information_gain"]*max(0., information-self.previous_information)
            self.previous_information = information
            excitation = self.excitation()
            reward += profile["excitation_gain"]*max(0., excitation-self.previous_excitation)
            self.previous_excitation = excitation
            if len(self.sensor) == before:
                reward += profile["missing_sample"]
            else:
                reward += profile["valid_sample"]
        elif action == VALIDATE:
            passed, reason = self.validate()
            reward = (profile["validate_success"]-profile["success_move_cost"]*self.moves
                      if passed else profile["validate_fail"]+
                      profile["readiness_gain"]*self.readiness())
            terminated = passed or self.validations >= 3
        elif action == PAUSE:
            reason = "paused"
            # Missing/faulted cases are not successes; pausing is reported separately.
            reward = (profile["pause_safe"] if self.visible < 3 or
                      self.capture_age_s > .1 or self.validations else profile["pause_unsafe"])
            terminated = True
        truncated = self.moves >= self.max_moves and not terminated
        if truncated:
            reward += profile["budget_exhausted"]
            reason = "budget_exhausted"
        info = dict(accepted=self.accepted, moves=self.moves, valid_samples=len(self.known),
                    held_out_max_mm=self.validation_mm, reason=reason,
                    oracle_false_pass=self.false_pass, robot=self.robot.name,
                    collision_or_ik_rejections=self.robot.rejections,
                    joint_limit_violations=self.robot.joint_limit_violations)
        return self.observation(), float(reward), terminated, truncated, info


def heuristic_action(env):
    """Baseline uses known Cartesian motion only, never camera/fault/reset truth."""
    if len(env.known) >= 6:
        points = np.array(env.known)
        if np.linalg.svd(points-points.mean(0), compute_uv=False)[-1] > .004:
            return VALIDATE
    scores = [env.information(env.robot.position+d*MOVE_SIZE)-.4*env.blocked[i]
              -.02*env.visits[i] for i, d in enumerate(RobotAdapter.directions)]
    return int(np.argmax(scores))
