# FrameSafe

FrameSafe is an AI-assisted, simulation-tested commissioning, calibration, and
recovery tool for robot-sensor integrations.

It covers configuration as well as monitoring: declare the device contract,
map frames, record calibration evidence, validate the integration in simulation,
and approve a versioned configuration before simulated motion is enabled.

In active calibration mode, the simulated robot performs informative probe
motions, observes the sensor response, identifies units/axes/timing, solves the
robot-to-camera transform geometrically, and verifies it on held-out motions.

It tests whether units, coordinate frames, timing, calibration, and failure
behaviour still mean what the robot expects. The hackathon demonstration uses
an SO-101 digital twin only; no physical robot or medical device is controlled.

Read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) before implementation.

## Status

Hackathon implementation in progress.
