"""Active eye-to-hand calibration as a sequential decision problem.

Each episode is a new, unknown robot/camera installation: random camera pose,
units (m or mm), noise and occluders. The agent moves the tool with small
task-space probes and decides when to ask for validation. The geometry is not
learned: `fit_transform` (the team's solver) fits the transform, and four
held-out poses the agent never chooses must agree within 3 mm. Simulator truth
is used only to generate observations and to score oracle false passes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from framesafe_sim.calibration import fit_transform
from framesafe_sim.tracker import visible

from .robots import N_OCCLUDERS, PARK, Rig

DIRECTIONS = np.array(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)), float)
ACTION_NAMES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z", "validate")
VALIDATE = 6
STEP_M = 0.06
BUDGET = 16              # probe + held-out moves before the episode is abandoned
HELDOUT_POSES = 4
THRESHOLD_M = 0.003      # the contract's held-out limit
HALF_FOV = np.deg2rad(40)  # D435-like cone; outside it a bead is not seen
MIN_SV = 0.002           # fit_transform's excitation limits (kept in sync)
# Evidence rule (deterministic): the fit needs >= 3 tracked poses, so one lucky probe
# cannot pass held-out by chance. See README "What we found" for the measurement.
MIN_POSES = 3
COVERAGE_UNIT_M = 0.015  # feature/reward normaliser only, not an acceptance limit


def look_at(position, target):
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross((0, 0, 1), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    return Rotation.from_matrix(np.column_stack((right, up, forward))).as_quat()[[3, 0, 1, 2]]


@dataclass
class Episode:
    seed: int
    scale: float
    noise_m: float
    occluded: bool
    sensor: list = field(default_factory=list)   # (k, 3) observed bead points, sensor units
    world: list = field(default_factory=list)    # (k, 3) FK bead positions, metres
    poses: list = field(default_factory=list)    # FK centroid of each pose with >= 3 beads seen
    moves: int = 0
    validations: int = 0
    failed_validations: int = 0
    heldout: tuple | None = None
    tried: np.ndarray = field(default_factory=lambda: np.zeros(6))
    lost: np.ndarray = field(default_factory=lambda: np.zeros(6))
    trace: list = field(default_factory=list)
    done: bool = False
    accepted: bool = False
    reason: str = "running"
    heldout_max_m: float | None = None
    oracle_error_m: float | None = None
    estimate: tuple | None = None


class CalibrationEnv:
    def __init__(self, rig: Rig, randomise_camera=True):
        self.rig, self.randomise_camera = rig, randomise_camera
        self.m, self.d = rig.model, rig.data

    # ---------- world (simulator side) ----------
    def _forward(self):
        mujoco.mj_fwdPosition(self.m, self.d)

    def _beads_world(self):
        return self.d.site_xpos[self.rig.bead_sites].copy()

    def _observe(self):
        """Ray- and FOV-limited bead observation in the sensor frame (the only sensor data)."""
        rig, m, d = self.rig, self.m, self.d
        rotation = d.xmat[rig.camera_body].reshape(3, 3)
        origin = d.xpos[rig.camera_body]
        lens = origin + rotation[:, 2] * 0.03
        world = self._beads_world()
        mask = np.zeros(4, bool)
        for i, (p, g) in enumerate(zip(world, rig.bead_geoms)):
            local = (p - origin) @ rotation
            angle = np.arccos(np.clip(local[2] / max(np.linalg.norm(local), 1e-9), -1, 1))
            mask[i] = local[2] > 0.25 and angle < HALF_FOV and visible(m, d, lens, p, g, rig.camera_exclude)
        points = (world - origin) @ rotation + self.rng.normal(0, self.ep.noise_m, (4, 3))
        return points * self.ep.scale, world, mask

    def _set_arm(self, q):
        self.d.qpos[self.rig.qpos_adr] = np.clip(q, self.rig.ranges[:, 0] + 0.02, self.rig.ranges[:, 1] - 0.02)
        self._forward()

    def _ik_step(self, displacement):
        """Iterative damped least squares on the tool position: any arm, same probe vocabulary."""
        tool = self.rig.bead_sites[0]
        q0 = self.d.qpos[self.rig.qpos_adr].copy()
        target = self.d.site_xpos[tool] + displacement
        jac = np.zeros((3, self.m.nv))
        for _ in range(12):
            error = target - self.d.site_xpos[tool]
            if np.linalg.norm(error) < 5e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jac, None, tool)
            j = jac[:, self.rig.dof_adr]
            dq = j.T @ np.linalg.solve(j @ j.T + 0.01**2 * np.eye(3), error)
            self._set_arm(self.d.qpos[self.rig.qpos_adr] + np.clip(dq, -0.2, 0.2))
        q = self.d.qpos[self.rig.qpos_adr].copy()
        self._set_arm(q0)
        return q

    def _predict(self, direction):
        """Robot-side prediction (FK only): where the beads go and how much motion IK achieves."""
        q0 = self.d.qpos[self.rig.qpos_adr].copy()
        before = self._beads_world()
        self._set_arm(self._ik_step(direction * STEP_M))
        after = self._beads_world()
        self._set_arm(q0)
        achieved = float(np.dot(after.mean(0) - before.mean(0), direction) / STEP_M)
        return after, achieved

    # ---------- episode ----------
    def reset(self, seed: int) -> Episode:
        rig, m, d = self.rig, self.m, self.d
        self.rng = rng = np.random.default_rng(seed)
        self.ep = ep = Episode(seed=seed, scale=float(rng.choice((1.0, 1000.0))),
                               noise_m=float(rng.uniform(0.0001, 0.0004)), occluded=bool(rng.random() < 0.5))
        d.qpos[:] = rig.home
        q = rig.home[rig.qpos_adr] + rng.uniform(-0.15, 0.15, rig.dof)
        self._set_arm(q)
        centre = rig.workspace_centre
        if self.randomise_camera:
            if rig.family.startswith("chain"):
                azimuth, radius = rng.uniform(0, 2 * np.pi), rng.uniform(1.2, 2.0)
                cam = centre + np.array((radius * np.cos(azimuth), radius * np.sin(azimuth), 0))
                cam[2] = rng.uniform(1.3, 2.1)
            else:
                cam = rig.camera_nominal + rng.uniform(-0.3, 0.3, 3)
            m.body_pos[rig.camera_body] = cam
            m.body_quat[rig.camera_body] = look_at(cam, centre + rng.uniform(-0.1, 0.1, 3))
        for k, body in enumerate(rig.occluders):
            mocap = m.body_mocapid[body]
            if ep.occluded and k == 0 or ep.occluded and rng.random() < 0.4:
                # A post partway along the camera's line of sight, offset to one side.
                cam = m.body_pos[rig.camera_body]
                along = centre + rng.uniform(0.35, 0.6) * (cam - centre)
                side = np.cross(cam - centre, (0, 0, 1))
                side /= np.linalg.norm(side)
                d.mocap_pos[mocap] = along + side * rng.uniform(-0.18, 0.18) + (0, 0, -0.1)
            else:
                d.mocap_pos[mocap] = PARK
        self._forward()
        # Held-out poses: drawn by the environment, never by the policy.
        self.heldout_q = [q + rng.uniform(-0.25, 0.25, rig.dof) for _ in range(HELDOUT_POSES)]
        self._record()
        return ep

    def _record(self):
        sensor, world, mask = self._observe()
        self.ep.sensor.extend(sensor[mask])
        self.ep.world.extend(world[mask])
        if mask.sum() >= 3:
            self.ep.poses.append(world.mean(0))
        return int(mask.sum())

    @staticmethod
    def _pose_spread(p):
        """Weakest-axis spread of points, padded so 2–3 poses still give a graded signal."""
        if len(p) < 2:
            return 0.0
        sv = np.linalg.svd(p - p.mean(0), compute_uv=False)
        sv = np.pad(sv, (0, 3 - len(sv)))
        return float(sv[-1] / np.sqrt(len(p)) + 0.25 * sv[-2] / np.sqrt(len(p)))

    def coverage(self):
        """RMS spread of tracked tool poses along their weakest axis (robot FK only)."""
        p = np.array(self.ep.poses)
        if len(p) < 2:
            return 0.0
        return float(np.linalg.svd(p - p.mean(0), compute_uv=False)[-1] / np.sqrt(len(p)))

    def spread(self, world=None):
        w = np.array(self.ep.world if world is None else world)
        if len(w) < 2:
            return np.zeros(3)
        return np.linalg.svd(w - w.mean(0), compute_uv=False)

    def step(self, action: int) -> float:
        ep = self.ep
        if action == VALIDATE:
            reward = self._validate()
        else:
            direction = DIRECTIONS[action]
            before = self.coverage()
            self._set_arm(self._ik_step(direction * STEP_M))
            ep.moves += 1
            seen = self._record()
            ep.tried[action] += 1
            ep.lost[action] += seen < 4
            after = self.coverage()
            reward = float(np.clip((after - before) / COVERAGE_UNIT_M, 0, 1.5)) - 0.15 - (0.6 if seen == 0 else 0.0)
        ep.trace.append(dict(action=ACTION_NAMES[action], reward=round(reward, 4),
                             points=len(ep.world), moves=ep.moves))
        if not ep.done and ep.moves >= BUDGET:
            ep.done, ep.reason = True, ep.reason if ep.reason != "running" else "budget_exhausted"
        return reward

    def _validate(self) -> float:
        ep = self.ep
        ep.validations += 1
        sensor, world = np.array(ep.sensor), np.array(ep.world)
        if len(ep.poses) < MIN_POSES:
            ep.failed_validations += 1
            ep.reason = "insufficient_coverage"
            return -1.0
        try:
            estimate = fit_transform(sensor, world)
        except (ValueError, np.linalg.LinAlgError):
            ep.failed_validations += 1
            ep.reason = "insufficient_excitation"
            return -1.0
        if ep.heldout is None:  # Visit the held-out poses once; they cost real moves.
            q0 = self.d.qpos[self.rig.qpos_adr].copy()
            hs, hw = [], []
            for q in self.heldout_q:
                self._set_arm(q)
                s, w, mask = self._observe()
                hs.extend(s[mask])
                hw.extend(w[mask])
            self._set_arm(q0)
            ep.moves += HELDOUT_POSES
            ep.heldout = (np.array(hs), np.array(hw))
        hs, hw = ep.heldout
        if len(hs) < 4:
            ep.failed_validations += 1
            ep.reason = "heldout_unobservable"
            return -1.5
        scale, rotation, translation = estimate
        errors = np.linalg.norm(scale * hs @ rotation.T + translation - hw, axis=1)
        ep.heldout_max_m = float(errors.max())
        if ep.heldout_max_m >= THRESHOLD_M:
            ep.failed_validations += 1
            ep.reason = "heldout_rejected"
            return -1.5
        ep.accepted, ep.done, ep.reason, ep.estimate = True, True, "accepted", estimate
        ep.oracle_error_m = self._oracle_error(estimate)
        return 6.0

    def _oracle_error(self, estimate):
        """Scoring only: compare the accepted transform with simulator truth on workspace points."""
        rig, d = self.rig, self.d
        rotation = d.xmat[rig.camera_body].reshape(3, 3)
        origin = d.xpos[rig.camera_body]
        pts = rig.workspace_centre + self.rng.uniform(-0.10, 0.10, (64, 3))
        sensor = (pts - origin) @ rotation * self.ep.scale
        scale, r, t = estimate
        return float(np.linalg.norm(scale * sensor @ r.T + t - pts, axis=1).max())

    # ---------- robot-agnostic features (no simulator truth) ----------
    def features(self):
        ep = self.ep
        poses = np.array(ep.poses) if ep.poses else np.zeros((0, 3))
        now = self._pose_spread(poses)
        per_action = []
        for a, direction in enumerate(DIRECTIONS):
            predicted, achieved = self._predict(direction)
            gain = self._pose_spread(np.vstack((poses, predicted.mean(0)))) - now
            gain = gain / COVERAGE_UNIT_M
            loss_rate = (ep.lost[a] + 0.5) / (ep.tried[a] + 1.0)
            per_action.append((np.clip(gain, -1, 2), loss_rate, np.clip(achieved, 0, 1.2), ep.tried[a] / 4.0))
        cover = np.clip(self.coverage() / COVERAGE_UNIT_M, 0, 3) if len(ep.poses) >= MIN_POSES else 0.0
        shared = np.array((cover, len(ep.poses) / 8.0, ep.failed_validations, ep.moves / BUDGET))
        return np.array(per_action), shared
