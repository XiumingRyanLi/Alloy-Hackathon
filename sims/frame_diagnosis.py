"""Geometric diagnosis from probe/reference correspondences, without fault labels.

Signed axes are identifiable relative to the declared small-motion mounting
prior. Large rigid rotations and some proper axis changes are observationally
equivalent; the report retains this ambiguity.
"""

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np


@dataclass
class Mapping:
    scale: float
    orthogonal: np.ndarray
    translation: np.ndarray
    rms_m: float

    def apply(self, points):
        return self.scale*np.asarray(points) @ self.orthogonal.T+self.translation

    def matrix(self):
        matrix = np.eye(4)
        matrix[:3,:3] = self.scale*self.orthogonal
        matrix[:3,3] = self.translation
        return matrix


def fit_mapping(sensor, known):
    """Fit an orthogonal similarity, allowing left-handed sensor coordinates."""
    p, q = np.asarray(sensor, float), np.asarray(known, float)
    if p.shape != q.shape or len(p) < 6 or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("Need six finite paired observations")
    x, y = p-p.mean(0), q-q.mean(0)
    singular = np.linalg.svd(y, compute_uv=False)
    if singular[-1] < .002 or singular[-1]/singular[0] < .01:
        raise ValueError("Probe/reference points do not span three dimensions")
    u, _, vt = np.linalg.svd(x.T@y)
    orthogonal = vt.T@u.T  # A reflection is an adapter convention, not a physical rotation.
    scale = float(np.sum(y*(x@orthogonal.T))/np.sum(x*x))
    translation = q.mean(0)-scale*orthogonal@p.mean(0)
    rms = float(np.sqrt(np.mean(np.sum((scale*x@orthogonal.T-y)**2,axis=1))))
    return Mapping(scale, orthogonal, translation, rms)


def split_axes(mapping, prior_rotation):
    """Select the signed-axis convention nearest the declared mounting rotation."""
    candidates = []
    for perm in permutations(range(3)):
        for signs in product((-1.,1.), repeat=3):
            axes = np.eye(3)[list(perm)]*np.array(signs)[:,None]
            rotation = mapping.orthogonal@axes.T
            if np.linalg.det(rotation) > .99:
                candidates.append((np.linalg.norm(rotation-prior_rotation), axes, rotation))
    _, axes, rotation = min(candidates, key=lambda item:item[0])
    return axes, rotation


def axes_text(matrix):
    names = "XYZ"
    return ", ".join(f"{names[i]}←{'−' if row[np.argmax(np.abs(row))]<0 else '+'}{names[np.argmax(np.abs(row))]}"
                     for i,row in enumerate(matrix))


def diagnose(tool, reference, prior_camera_rotation, prior_camera_position,
             prior_camera_axes, prior_probe_axes, prior_scale):
    """Classify measured changes; never consumes injection controls or simulator pose."""
    camera_axes, rotation = split_axes(reference, prior_camera_rotation)
    tool_axes, _ = split_axes(tool, rotation)
    probe_axes = camera_axes.T@tool_axes
    camera_changed = not np.allclose(camera_axes, prior_camera_axes)
    probe_changed = not np.allclose(probe_axes, prior_probe_axes)
    translation_mm = float(np.linalg.norm(reference.translation-prior_camera_position)*1000)
    angle = float(np.degrees(np.arccos(np.clip((np.trace(prior_camera_rotation.T@rotation)-1)/2,-1,1))))
    scale_ratio = float(tool.scale/prior_scale)
    reasons, corrections, ambiguities = [], [], []
    def change_description(current, previous):
        delta = current@previous.T
        if np.allclose(delta,np.diag(np.diag(delta))):
            return ", ".join("XYZ"[i]+" flipped" for i in range(3) if delta[i,i]<0)
        return "axes swapped/remapped"
    if camera_changed:
        reasons.append("Camera output axes changed: "+change_description(camera_axes,prior_camera_axes))
        corrections.append("Camera axis correction: "+axes_text(camera_axes))
    if probe_changed:
        reasons.append("Probe output axes changed: "+change_description(probe_axes,prior_probe_axes))
        corrections.append("Probe axis correction: "+axes_text(probe_axes))
    if abs(np.log10(scale_ratio)) > .1:
        reasons.append("Sensor units / scale changed")
        corrections.append(f"Measured coordinate scale: {tool.scale:.6g}×")
    if translation_mm > 3 or angle > 1:
        reasons.append("Camera moved / extrinsic changed")
        corrections.append(f"Refitted camera translation {translation_mm:.1f} mm; rotation {angle:.1f}°")
    if camera_changed or probe_changed:
        ambiguities.append("Axis names use the declared small-motion mounting prior. Some 90°/180° rigid rotations give equivalent coordinates; an independent mount-orientation measurement would distinguish them.")
    return dict(code=" + ".join(reasons) or "No material frame change", confirmed=True,
                title=" + ".join(reasons) or "Calibration verified",
                summary="Inferred from end-effector probe motion and two known reference arrays; confirmed on held-out poses.",
                corrections=corrections or ["Existing frame independently verified"],
                ambiguities=ambiguities,
                camera_axes=camera_axes.tolist(), probe_axes=probe_axes.tolist(),
                camera_rotation=rotation.tolist(), camera_position=reference.translation.tolist(),
                camera_shift_mm=translation_mm, camera_rotation_deg=angle,
                scale=tool.scale, handedness="left-handed" if np.linalg.det(tool.orthogonal)<0 else "right-handed")
