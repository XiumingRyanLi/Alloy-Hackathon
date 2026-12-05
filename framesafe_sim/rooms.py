"""Reusable room definitions for robot-sensor commissioning experiments."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoomDefinition:
    """A room plus the calibration topology it is intended to exercise."""

    name: str
    title: str
    description: str
    camera_mode: str
    split: str
    worldbody_xml: str
    camera_body: str | None
    reference_site: str
    target_site: str
    robot_mount_position: tuple[float, float, float]
    visual_hide_geom_names: tuple[str, ...]


COMMISSIONING_LAB = RoomDefinition(
    name="commissioning_lab",
    title="Commissioning Lab",
    description="SO-101 with a fixed external pose camera and calibration target.",
    camera_mode="eye_to_hand",
    split="train",
    camera_body="tracking_camera",
    reference_site="fixed_reference",
    target_site="tracked_target",
    robot_mount_position=(0.08, 0.0, 0.16),
    visual_hide_geom_names=(
        "lab_floor",
        "lab_back_wall",
        "lab_bench",
        "lab_robot_mount",
        "calibration_board",
    ),
    worldbody_xml=r"""
      <light name="lab_key" pos="0 -1 1.8" dir="0 0.5 -1" diffuse="0.9 0.9 0.9"/>
      <geom name="lab_floor" type="plane" size="2 2 0.05" rgba="0.82 0.84 0.86 1"/>
      <geom name="lab_back_wall" type="box" pos="-0.9 0 0.75" size="0.03 1.2 0.75"
            rgba="0.92 0.94 0.96 1" contype="0" conaffinity="0"/>
      <geom name="lab_bench" type="box" pos="-0.42 0 0.08" size="0.42 0.40 0.08"
            rgba="0.36 0.42 0.48 1"/>
      <geom name="lab_robot_mount" type="box" pos="0.08 0 0.12" size="0.07 0.09 0.04"
            rgba="0.30 0.34 0.38 1"/>
      <geom name="calibration_board" type="box" pos="-0.58 0.18 0.30" size="0.012 0.18 0.16"
            rgba="0.96 0.96 0.92 1" contype="0" conaffinity="0"/>
      <site name="fixed_reference" type="box" pos="-0.56 0.18 0.30" size="0.015 0.055 0.055"
            rgba="0.1 0.8 0.3 1"/>
      <site name="tracked_target" type="sphere" pos="-0.42 -0.12 0.24" size="0.025"
            rgba="0.95 0.2 0.2 1"/>
      <body name="tracking_camera" pos="0.28 -0.55 0.72" euler="1.20 0 0.45">
        <geom name="lab_camera" type="box" size="0.07 0.035 0.025"
              rgba="0.08 0.10 0.14 1" contype="0" conaffinity="0"/>
        <geom name="lab_camera_lens" type="cylinder" pos="0 -0.045 0" euler="1.5708 0 0"
              size="0.018 0.012" rgba="0.15 0.45 0.85 1" contype="0" conaffinity="0"/>
        <camera name="external_tracking_camera" fovy="55"/>
      </body>
    """,
)


ORTHOPAEDIC_THEATRE = RoomDefinition(
    name="orthopaedic_theatre",
    title="Orthopaedic Theatre",
    description=(
        "OMRON MoMa with an NDI Polaris Vega optical tracker, patient reference, "
        "and tracked tool target."
    ),
    camera_mode="eye_to_hand_with_reference",
    split="train",
    camera_body="tracking_camera",
    reference_site="fixed_reference",
    target_site="tracked_target",
    robot_mount_position=(0.18, 0.0, 0.31),
    visual_hide_geom_names=(
        "or_floor",
        "or_back_wall",
        "or_side_wall",
        "operating_table_base",
        "operating_table",
        "or_robot_mount",
        "patient_phantom",
        "sterile_drape",
        "tracker_pole",
        "tracker_boom",
        "monitor_cart",
        "monitor",
    ),
    worldbody_xml=r"""
      <light name="or_key" pos="-0.3 0 1.8" dir="0 0 -1" diffuse="1 1 1"/>
      <light name="or_fill" pos="0.7 -0.8 1.2" dir="-0.5 0.5 -1" diffuse="0.45 0.55 0.65"/>
      <geom name="or_floor" type="plane" size="2.5 2.5 0.05" rgba="0.72 0.82 0.82 1"/>
      <geom name="or_back_wall" type="box" pos="-1.25 0 0.9" size="0.03 1.45 0.9"
            rgba="0.88 0.94 0.93 1" contype="0" conaffinity="0"/>
      <geom name="or_side_wall" type="box" pos="0 -1.45 0.9" size="1.25 0.03 0.9"
            rgba="0.90 0.95 0.94 1" contype="0" conaffinity="0"/>
      <geom name="operating_table_base" type="box" pos="-0.48 0 0.10" size="0.12 0.16 0.10"
            rgba="0.38 0.43 0.45 1"/>
      <geom name="operating_table" type="box" pos="-0.48 0 0.24" size="0.62 0.30 0.045"
            rgba="0.12 0.42 0.48 1"/>
      <geom name="or_robot_mount" type="box" pos="0.18 0 0.25" size="0.07 0.10 0.06"
            rgba="0.32 0.36 0.39 1"/>
      <geom name="patient_phantom" type="box" pos="-0.50 0 0.33" size="0.43 0.16 0.045"
            rgba="0.88 0.68 0.55 1" contype="0" conaffinity="0"/>
      <geom name="sterile_drape" type="box" pos="-0.48 0 0.385" size="0.36 0.22 0.012"
            rgba="0.22 0.70 0.72 0.92" contype="0" conaffinity="0"/>
      <site name="fixed_reference" type="box" pos="-0.30 0.19 0.42" size="0.018 0.055 0.055"
            rgba="0.1 0.9 0.35 1"/>
      <site name="tracked_target" type="sphere" pos="-0.56 0 0.43" size="0.025"
            rgba="0.95 0.15 0.15 1"/>
      <geom name="tracker_pole" type="cylinder" pos="0.62 -0.72 0.70" size="0.035 0.70"
            rgba="0.28 0.30 0.33 1" contype="0" conaffinity="0"/>
      <geom name="tracker_boom" type="box" pos="0.32 -0.72 1.37" size="0.32 0.030 0.030"
            rgba="0.28 0.30 0.33 1" contype="0" conaffinity="0"/>
      <!-- Polaris Vega dimensional proxy: published envelope 591 x 103 x 106 mm. -->
      <body name="tracking_camera" pos="0.00 -0.72 1.34" euler="1.30 0 0">
        <geom name="polaris_vega_body" type="box" size="0.2955 0.0515 0.053"
              rgba="0.72 0.74 0.76 1" contype="0" conaffinity="0"/>
        <geom name="polaris_vega_left_cap" type="box" pos="-0.267 0 0" size="0.029 0.054 0.056"
              rgba="0.055 0.065 0.075 1" contype="0" conaffinity="0"/>
        <geom name="polaris_vega_right_cap" type="box" pos="0.267 0 0" size="0.029 0.054 0.056"
              rgba="0.055 0.065 0.075 1" contype="0" conaffinity="0"/>
        <geom name="tracker_left_lens" type="cylinder" pos="-0.165 -0.058 0" euler="1.5708 0 0"
              size="0.027 0.009" rgba="0.03 0.08 0.12 1" contype="0" conaffinity="0"/>
        <geom name="tracker_right_lens" type="cylinder" pos="0.165 -0.058 0" euler="1.5708 0 0"
              size="0.027 0.009" rgba="0.03 0.08 0.12 1" contype="0" conaffinity="0"/>
        <geom name="tracker_status" type="box" pos="0 -0.057 -0.034" size="0.038 0.008 0.006"
              rgba="0.10 0.75 0.28 1" contype="0" conaffinity="0"/>
        <site name="polaris_vega_frame" type="sphere" size="0.012" rgba="0.1 0.6 1 1"/>
        <camera name="optical_tracking_camera" fovy="48"/>
      </body>
      <geom name="monitor_cart" type="box" pos="0.70 0.55 0.34" size="0.18 0.20 0.34"
            rgba="0.65 0.68 0.70 1" contype="0" conaffinity="0"/>
      <geom name="monitor" type="box" pos="0.70 0.55 0.82" size="0.22 0.035 0.16"
            rgba="0.05 0.08 0.10 1" contype="0" conaffinity="0"/>
    """,
)


LAPAROSCOPIC_THEATRE = RoomDefinition(
    name="laparoscopic_theatre",
    title="Laparoscopic Theatre",
    description="Held-out wrist-camera topology with restricted visibility and occlusion.",
    camera_mode="eye_in_hand",
    split="held_out",
    camera_body=None,
    reference_site="fixed_reference",
    target_site="tracked_target",
    robot_mount_position=(0.18, 0.0, 0.32),
    visual_hide_geom_names=(
        "lap_floor",
        "lap_back_wall",
        "lap_table_base",
        "lap_table",
        "lap_robot_mount",
        "abdomen_phantom",
        "lap_drape",
        "trocar_left",
        "trocar_right",
        "vision_tower",
        "vision_monitor",
    ),
    worldbody_xml=r"""
      <light name="lap_key" pos="-0.25 0 1.7" dir="0 0 -1" diffuse="0.9 0.9 0.95"/>
      <geom name="lap_floor" type="plane" size="2.5 2.5 0.05" rgba="0.76 0.82 0.84 1"/>
      <geom name="lap_back_wall" type="box" pos="-1.25 0 0.9" size="0.03 1.45 0.9"
            rgba="0.91 0.94 0.96 1" contype="0" conaffinity="0"/>
      <geom name="lap_table_base" type="box" pos="-0.50 0 0.11" size="0.13 0.15 0.11"
            rgba="0.35 0.38 0.42 1"/>
      <geom name="lap_table" type="box" pos="-0.50 0 0.25" size="0.62 0.30 0.045"
            rgba="0.15 0.48 0.54 1"/>
      <geom name="lap_robot_mount" type="box" pos="0.18 0 0.26" size="0.07 0.10 0.06"
            rgba="0.32 0.36 0.39 1"/>
      <geom name="abdomen_phantom" type="box" pos="-0.50 0 0.36" size="0.30 0.20 0.07"
            rgba="0.84 0.60 0.48 1" contype="0" conaffinity="0"/>
      <geom name="lap_drape" type="box" pos="-0.50 0 0.445" size="0.40 0.25 0.012"
            rgba="0.18 0.66 0.70 0.92" contype="0" conaffinity="0"/>
      <geom name="trocar_left" type="cylinder" pos="-0.48 -0.08 0.49" size="0.012 0.055"
            rgba="0.25 0.28 0.30 1" contype="0" conaffinity="0"/>
      <geom name="trocar_right" type="cylinder" pos="-0.48 0.08 0.49" size="0.012 0.055"
            rgba="0.25 0.28 0.30 1" contype="0" conaffinity="0"/>
      <site name="fixed_reference" type="box" pos="-0.28 0.18 0.46" size="0.018 0.05 0.05"
            rgba="0.1 0.9 0.35 1"/>
      <site name="tracked_target" type="sphere" pos="-0.50 0 0.48" size="0.022"
            rgba="0.95 0.15 0.15 1"/>
      <geom name="vision_tower" type="box" pos="0.64 0.52 0.42" size="0.20 0.18 0.42"
            rgba="0.58 0.61 0.64 1" contype="0" conaffinity="0"/>
      <geom name="vision_monitor" type="box" pos="0.64 0.52 0.96" size="0.25 0.035 0.18"
            rgba="0.04 0.06 0.08 1" contype="0" conaffinity="0"/>
    """,
)


ROOMS = {
    room.name: room
    for room in (COMMISSIONING_LAB, ORTHOPAEDIC_THEATRE, LAPAROSCOPIC_THEATRE)
}
