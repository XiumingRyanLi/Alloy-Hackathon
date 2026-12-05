"""Small Viser renderer for MuJoCo primitives and meshes."""

from __future__ import annotations

import time
import json
import struct

import mujoco
import numpy as np
import viser
from scipy.spatial.transform import Rotation

from .calibration import CalibrationDemo


def _resize_theatre_bed(glb: bytes) -> bytes:
    """Resize the named bed node; preserve the source asset and every other node."""
    chunks = []
    offset = 12
    while offset < len(glb):
        length, kind = struct.unpack_from("<II", glb, offset)
        payload = glb[offset + 8 : offset + 8 + length]
        if kind == 0x4E4F534A:
            document = json.loads(payload)
            for node in document.get("nodes", []):
                if node.get("name") != "operating_table":
                    continue
                factors = (0.70, 0.65, 0.70)  # glTF uses Y for height.
                if "matrix" in node:
                    matrix = np.array(node["matrix"]).reshape(4, 4, order="F")
                    matrix[:3, :3] = matrix[:3, :3] @ np.diag(factors)
                    matrix[1, 3] *= factors[1]
                    node["matrix"] = matrix.flatten(order="F").tolist()
                else:
                    node["scale"] = (np.array(node.get("scale", [1, 1, 1])) * factors).tolist()
                    node.setdefault("translation", [0, 0, 0])[1] *= factors[1]
            payload = json.dumps(document, separators=(",", ":")).encode()
            payload += b" " * (-len(payload) % 4)
        chunks.append(struct.pack("<II", len(payload), kind) + payload)
        offset += 8 + length
    body = b"".join(chunks)
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def _rotation_wxyz(matrix: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(matrix.reshape(3, 3)).as_quat()
    return np.array((xyzw[3], xyzw[0], xyzw[1], xyzw[2]))


def _rgba(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    material_id = int(model.geom_matid[geom_id])
    if material_id >= 0:
        return np.asarray(model.mat_rgba[material_id], dtype=np.float64)
    return np.asarray(model.geom_rgba[geom_id], dtype=np.float64)


class MujocoViserScene:
    """Render common MuJoCo geom types in a browser and update their poses."""

    def __init__(
        self,
        server: viser.ViserServer,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        hidden_geom_names: tuple[str, ...] = (),
        robot_label: str = "Robot",
    ):
        self.server = server
        self.model = model
        self.data = data
        self.handles: dict[int, object] = {}
        self.site_handles: dict[int, object] = {}
        self.label_handles: dict[int, object] = {}
        self.collision_handles: dict[int, object] = {}
        server.scene.set_up_direction("+z")
        hidden_geom_ids = {
            geom_id
            for name in hidden_geom_names
            if (geom_id := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
        }

        for geom_id in range(model.ngeom):
            if geom_id in hidden_geom_ids:
                continue
            geom_type = int(model.geom_type[geom_id])
            group = int(model.geom_group[geom_id])
            if geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE) or group in {3, 4}:
                continue

            rgba = _rgba(model, geom_id)
            color = tuple(int(round(channel * 255.0)) for channel in rgba[:3])
            opacity = float(rgba[3])
            name = f"/mujoco/geom_{geom_id:03d}"
            position = np.asarray(data.geom_xpos[geom_id])
            wxyz = _rotation_wxyz(np.asarray(data.geom_xmat[geom_id]))

            if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(model.geom_dataid[geom_id])
                v0 = int(model.mesh_vertadr[mesh_id])
                vn = int(model.mesh_vertnum[mesh_id])
                f0 = int(model.mesh_faceadr[mesh_id])
                fn = int(model.mesh_facenum[mesh_id])
                handle = server.scene.add_mesh_simple(
                    name,
                    np.asarray(model.mesh_vert[v0 : v0 + vn], dtype=np.float32),
                    np.asarray(model.mesh_face[f0 : f0 + fn], dtype=np.uint32),
                    color=color,
                    opacity=opacity,
                    position=position,
                    wxyz=wxyz,
                    side="double",
                )
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
                handle = server.scene.add_box(
                    name,
                    color=color,
                    dimensions=2.0 * np.asarray(model.geom_size[geom_id]),
                    opacity=opacity,
                    position=position,
                    wxyz=wxyz,
                )
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                radius, half_height = (float(value) for value in model.geom_size[geom_id, :2])
                handle = server.scene.add_cylinder(
                    name,
                    radius=radius,
                    height=2.0 * half_height,
                    color=color,
                    opacity=opacity,
                    position=position,
                    wxyz=wxyz,
                )
            elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                handle = server.scene.add_icosphere(
                    name,
                    radius=float(model.geom_size[geom_id, 0]),
                    color=color,
                    opacity=opacity,
                    position=position,
                    wxyz=wxyz,
                )
            else:
                continue
            self.handles[geom_id] = handle

        site_labels = {
            "fixed_reference": "Fixed Reference",
            "tracked_target": "Tracked Target",
            "gripperframe": "Tool Frame",
            "tracking_camera_frame": "RealSense D435i",
            "robot_base_frame": robot_label,
            "polaris_vega_frame": "NDI Polaris Vega",
            "moma_base_frame": "OMRON MoMa",
        }
        for site_id in range(model.nsite):
            site_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, site_id)
            if site_name not in site_labels:
                continue
            self.site_handles[site_id] = server.scene.add_frame(
                f"/frames/{site_name}",
                position=np.asarray(data.site_xpos[site_id]),
                wxyz=_rotation_wxyz(np.asarray(data.site_xmat[site_id])),
                axes_length=0.09,
                axes_radius=0.004,
            )
            self.label_handles[site_id] = server.scene.add_label(
                f"/frames/{site_name}/label",
                site_labels[site_name],
                position=(0.0, 0.0, 0.07),
            )

        server.scene.add_grid(
            "/room_grid",
            width=3.0,
            height=3.0,
            cell_size=0.1,
            section_size=0.5,
            plane="xy",
            plane_opacity=0.12,
            position=(0.0, 0.0, 0.002),
        )
        # Draw the actual MuJoCo collision meshes and primitive bounding frames.
        for geom_id in range(model.ngeom):
            if not (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]):
                continue
            kind = int(model.geom_type[geom_id])
            if kind == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            kwargs = dict(color=(40, 205, 245), wireframe=True, opacity=0.35,
                          position=np.asarray(data.geom_xpos[geom_id]),
                          wxyz=_rotation_wxyz(np.asarray(data.geom_xmat[geom_id])))
            name = f"/collision/geom_{geom_id}"
            if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(model.geom_dataid[geom_id])
                v0, vn = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
                f0, fn = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
                handle = server.scene.add_mesh_simple(
                    name, model.mesh_vert[v0:v0+vn], model.mesh_face[f0:f0+fn], **kwargs
                )
            else:
                size = np.asarray(model.geom_size[geom_id]).copy()
                if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                    size[:] = size[0]
                elif kind in {int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)}:
                    size = np.array((size[0], size[0], size[1] + (size[0] if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0)))
                handle = server.scene.add_box(name, dimensions=2*size, **kwargs)
            self.collision_handles[geom_id] = handle
        self.collision_toggle = server.gui.add_checkbox("Show collision frames", initial_value=True)

    def update(self) -> None:
        with self.server.atomic():
            touching = {
                int(g) for contact in self.data.contact[:self.data.ncon]
                if contact.dist < 0 for g in (contact.geom1, contact.geom2)
            }
            for geom_id, handle in self.collision_handles.items():
                handle.position = np.asarray(self.data.geom_xpos[geom_id])
                handle.wxyz = _rotation_wxyz(np.asarray(self.data.geom_xmat[geom_id]))
                handle.visible = self.collision_toggle.value
                handle.color = (255, 80, 55) if geom_id in touching else (40, 205, 245)
            for geom_id, handle in self.handles.items():
                handle.position = np.asarray(self.data.geom_xpos[geom_id])
                handle.wxyz = _rotation_wxyz(np.asarray(self.data.geom_xmat[geom_id]))
            for site_id, handle in self.site_handles.items():
                handle.position = np.asarray(self.data.site_xpos[site_id])
                handle.wxyz = _rotation_wxyz(np.asarray(self.data.site_xmat[site_id]))


def run_browser(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    title: str,
    description: str,
    camera_mode: str,
    host: str,
    port: int,
    visual_glb: str | None = None,
    hidden_geom_names: tuple[str, ...] = (),
    robot_label: str = "Robot",
) -> None:
    server = viser.ViserServer(host=host, port=port, label=title)
    scene = MujocoViserScene(
        server,
        model,
        data,
        hidden_geom_names=hidden_geom_names if visual_glb is not None else (),
        robot_label=robot_label,
    )
    if visual_glb is not None:
        with open(visual_glb, "rb") as glb_file:
            server.scene.add_glb(
                "/visual_environment/operating_theatre",
                _resize_theatre_bed(glb_file.read()),
                wxyz=(0.70710678, 0.70710678, 0.0, 0.0),
            )

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = (-1.6, -2.7, 1.65)
        client.camera.look_at = (-0.20, -0.40, 0.75)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    server.gui.add_markdown(
        f"### {title}\n\n{description}\n\n"
        "[TidyBot](http://127.0.0.1:8081) · "
        "[Panda](http://127.0.0.1:8082) · "
        "[UR5e](http://127.0.0.1:8083)\n\nSimulation only."
    )

    demo = None
    if (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe") >= 0
        and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tracking_camera_frame") >= 0
    ):
        demo = CalibrationDemo(server, model, data)

    while True:
        started = time.monotonic()
        # Advance a full render interval: the old loop ran physics ~16x too slowly.
        for _ in range(max(1, round((1.0 / 30.0) / model.opt.timestep))):
            if demo is not None:
                demo.advance_motion(model.opt.timestep)
            mujoco.mj_step(model, data)
        if demo is not None:
            demo.tick(1.0 / 30.0)
        mujoco.mj_forward(model, data)
        scene.update()
        time.sleep(max(0.0, 1.0 / 30.0 - (time.monotonic() - started)))
