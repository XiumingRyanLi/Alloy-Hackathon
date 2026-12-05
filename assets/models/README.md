# Hardware model provenance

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
