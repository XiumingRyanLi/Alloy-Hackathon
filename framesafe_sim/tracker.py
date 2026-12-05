"""Ray-occluded synthetic optical tracker; no rendered images are involved."""

from dataclasses import dataclass

import mujoco
import numpy as np


MARKER_NAMES = ("red", "green", "blue", "white")
# Four identified, asymmetric, non-coplanar beads, centred about the rigid origin.
PATTERN = np.array(((-.045, -.025, .025), (.040, -.015, .025),
                    (.005, .040, -.050), (.025, .020, .060)))
PATTERN -= PATTERN.mean(axis=0)
COLOURS = ((1, .04, .04, 1), (.04, 1, .08, 1), (.04, .20, 1, 1), (1, 1, 1, 1))


def kabsch(pattern, observed):
    """Rigid fit observed = pattern @ rotation.T + translation, with proper rotation."""
    p, q = np.asarray(pattern, float), np.asarray(observed, float)
    if len(p) < 3 or p.shape != q.shape or not np.isfinite(q).all():
        raise ValueError("Need at least three finite corresponding marker points")
    x, y = p-p.mean(0), q-q.mean(0)
    if np.linalg.svd(x, compute_uv=False)[1] < 1e-6:
        raise ValueError("Marker pattern is collinear")
    u, _, vt = np.linalg.svd(x.T @ y)
    correction = np.diag((1., 1., np.sign(np.linalg.det(vt.T @ u.T))))
    rotation = vt.T @ correction @ u.T
    translation = q.mean(0)-rotation @ p.mean(0)
    rms = float(np.sqrt(np.mean(np.sum((p @ rotation.T+translation-q)**2, axis=1))))
    return rotation, translation, rms


def visible(model, data, lens_position, sphere_position, bead_geom, excluded_body=-1):
    """Only accept the target bead or an unobstructed ray, not any geom on its body."""
    delta = sphere_position-lens_position
    distance = float(np.linalg.norm(delta))
    if distance < 1e-9:
        return False
    hit = np.array([-1], dtype=np.int32)
    # Use visual meshes (2), ordinary room geometry (0/1), and beads (5).
    # Collision approximations (3) duplicate visuals; obsolete hidden decor is (4).
    groups = np.array((1, 1, 1, 0, 0, 1), dtype=np.uint8)
    first = mujoco.mj_ray(model, data, np.asarray(lens_position, float),
                          delta/distance, groups, 1, excluded_body, hit)
    return bool(hit[0] < 0 or hit[0] == bead_geom or first >= distance-1e-3)


@dataclass
class TrackerObservation:
    timestamp_s: float
    visible: np.ndarray
    points_camera_m: np.ndarray
    rotation: np.ndarray | None
    translation: np.ndarray | None
    rms_m: float | None

    @property
    def tracked(self):
        return self.translation is not None

    def evidence(self):
        return dict(timestamp_s=self.timestamp_s, tracked=self.tracked,
                    visible_ids=[n for n, v in zip(MARKER_NAMES, self.visible) if v],
                    points_camera_m=[p.tolist() if v else None
                                     for p, v in zip(self.points_camera_m, self.visible)],
                    position_camera_m=None if not self.tracked else self.translation.tolist(),
                    rotation_camera=None if not self.tracked else self.rotation.tolist(),
                    rms_m=self.rms_m)


class OpticalTracker:
    def __init__(self, model, data, noise_m=.0002, seed=51):
        self.model, self.data = model, data
        self.noise_m = noise_m
        self.rng = np.random.default_rng(seed)
        self.camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tracking_camera")
        self.camera_housing = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "d435i")
        self.clusters = {}
        for name, prefix in (("tool", "optical"), ("target", "target"), ("base_reference", "base_reference")):
            sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_marker_{c}")
                     for c in MARKER_NAMES]
            geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}_bead_{c}")
                     for c in MARKER_NAMES]
            if min(sites+geoms) < 0:
                raise ValueError(f"Missing marker cluster {name}")
            self.clusters[name] = (sites, geoms)

    def sample(self, name, force_hidden=False):
        model, data = self.model, self.data
        sites, geoms = self.clusters[name]
        rotation = data.xmat[self.camera].reshape(3, 3)
        origin = data.xpos[self.camera]
        # Start at the front of the enlarged camera, clear of its housing/tripod head.
        lens = origin + rotation[:, 2]*.03
        world = data.site_xpos[sites]
        mask = np.array([not force_hidden and visible(model, data, lens, p, g, self.camera_housing)
                         for p, g in zip(world, geoms)], dtype=bool)
        points = np.full((4, 3), np.nan)
        points[mask] = (world[mask]-origin) @ rotation
        points[mask] += self.rng.normal(0, self.noise_m, (int(mask.sum()), 3))
        r, t, rms = (None, None, None)
        if mask.sum() >= 3:
            r, t, rms = kabsch(PATTERN[mask], points[mask])
        return TrackerObservation(float(data.time), mask, points, r, t, rms)
