# Hardware model provenance

## Current defaults: Stanford TidyBot and RealSense D435i

The current demo loads original model files and meshes from MuJoCo Menagerie,
revision `526cc497b73413ecd990200b926be9357c6e6b26`.

- `stanford_tidybot/tidybot.xml`: MIT licence for the base; the Kinova Gen3 and
  Robotiq gripper retain their upstream component licences as documented in
  the model README.
- `realsense_d435i/d435i.xml`: Apache-2.0.
- https://github.com/google-deepmind/mujoco_menagerie/tree/main/stanford_tidybot
- https://github.com/google-deepmind/mujoco_menagerie/tree/main/realsense_d435i

Models, meshes and licence files remain together in the external Menagerie
checkout. FrameSafe composes them at runtime and adds calibration frame sites;
it does not replace their mesh geometry with primitives.

The descriptions below document the earlier optional proxies.

## OMRON MoMa proxy

FrameSafe models the thesis-era MoMa as an OMRON LD-60 mobile base carrying a
TM5-700 six-axis collaborative arm. OMRON describes MoMa as an integration of
an LD-series AMR and TM collaborative arm rather than one fixed standard
product.

- LD-60 envelope: 699 mm long, 500 mm wide, 383 mm to the top of the covers.
- TM5-700: six joints, 700 mm class reach, 6 kg payload.
- Runtime model: `omron_moma_tm5_700.xml`.
- Geometry: hand-authored simulation proxy using published dimensions.

References:

- https://robotics.omron.com/products/mobile-robots/mobile-manipulator/
- https://automation.omron.com/en/us/support/cad-library
- https://github.com/TechmanRobotInc/tmr_ros2 (BSD-3-Clause robot description)

## NDI Polaris Vega proxy

The theatre model uses NDI's published 591 × 103 × 106 mm tracker envelope and
the documented optical frame/measurement-volume concept. It is a dimensional
proxy because NDI does not publish redistributable mechanical CAD with the
technical specification.

Reference:

- https://www.ndigital.com/polaris/

## Safety and claims

These models are for simulation and integration testing only. They are not
manufacturer CAD, medical devices, or validated clinical models. Do not use
them for physical clearance, collision safety, treatment, certification, or
control of real hardware.
