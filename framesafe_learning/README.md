# Learned calibration investigation (simulation only)

A PPO policy chooses the next bounded Cartesian probe. The same 45 observation
features and 8 actions work across different declared robot kinematics. A
MuJoCo adapter handles FK, damped IK, joint limits and sampled penetration veto.
The policy never receives the robot name, joint count, injected fault label or
true camera transform. The geometric solver and independent validation, not
the policy, approve a calibration.

This implements active experiment selection, not a universal calibration model.

## Actual experiment, 5 December 2026

- GPU run: [Antioch 3c678a8cf7d14cf8909e9b229fe8d71c](https://console.antioch.com/scenarios/3c678a8cf7d14cf8909e9b229fe8d71c?org_id=org_HnzN6KJUhcYpReO2).
- 131,072 PPO steps on an NVIDIA RTX PRO 6000 Blackwell, `torch_device=cuda`.
  Training/evaluation took 248 seconds inside the experiment. This is MuJoCo
  kinematic calibration running on an Antioch GPU service, **not Isaac Lab
  dynamics training**. A small MLP is not GPU-bound; CPU is appropriate for
  subsequent quick iterations.
- Training: 12 randomized serial-arm instances (four environments, each with
  4-, 6- and 7-joint families). Camera position/orientation, axis signs/order,
  unit scale, noise and faults vary per episode. The arm instances themselves
  remain fixed within a run.
- Test robots: unseen 5-joint arm plus native Menagerie Panda, UR5e and TidyBot.
  None of those models was used for training. Menagerie revision:
  `526cc497b73413ecd990200b926be9357c6e6b26`.
- Frozen additional test: seeds 30001-30040 for each robot, 160 episodes total.
  112 are nominal/occluder cases and 48 deliberately stale/moved-reference
  cases. The latter should not be automatically approved.

| Investigator | Recoverable cases accepted | Mean moves on successful cases | Oracle false passes |
| --- | ---: | ---: | ---: |
| Untrained GPU checkpoint | 0/112 | not applicable | 0 |
| Fixed sequence | 97/112 | 9 | 0 |
| Information-gain heuristic | 95/112 | 5 | 0 |
| GPU-trained PPO | 94/112 | 5 | 0 |

**Promotion withheld.** Learning improved over the untrained checkpoint but did
not meet the predeclared reliability criterion against the fixed routine, and
did not outperform the heuristic. These sample results do not establish a
statistically reliable ranking between the top three strategies. A successful
five-move calibration is not evidence that every configuration will recover.

The original 32768-step candidate failed by selecting coplanar motions. It is
retained as `calibration-b781ecededea`; a controlled follow-up changed only
training budget, recorded in `experiments/calibration-v2.json`. Seeds 10001-10040
were inspected in that investigation and are a regression set, not a blind
model-selection test. Success geometry and thresholds stayed unchanged.

The two small frozen checkpoints are bundled under `policies/calibration-ppo-v2/`
with SHA-256 provenance; start with `PPO_BRIEF.md`. Full raw results/checkpoints
also live under ignored `recordings/`. Actual JSON/MCAP evidence was read-verified
in Alloy under `uploads/sdk-uploads/framesafe/runs/` for:

- `calibration-b781ecededea` (rejected short CPU run);
- `calibration-0a7b0ae95ab8` (longer CPU replication);
- `calibration-ae3f09b59bfe` (GPU run).
- `calibration-ae3f09b59bfe-crossrobot-30001` (all four test robots,
  matched untrained/fixed/heuristic/learned results).

The linked teammate `lrmate_batch` stacking run was inspected read-only and not
modified. Its task is different; it is not calibration training evidence.

## Launch the live test bench

```bash
uv sync --extra learning
uv run --extra learning python -m framesafe_learning.demo \
  --policy policies/calibration-ppo-v2/policy.zip \
  --menagerie /absolute/path/to/mujoco_menagerie --port 8090
```

Open http://127.0.0.1:8090. Pick a robot, scenario and investigator; reset to
apply them, then run the episode or step one decision. New random configuration
changes the sensor setup, not the checkpoint. The browser supports orbit/pan/
zoom. Motion previews are minimum-jerk interpolation capped at 8 deg/s and
15 deg/s². This separate experiment bench does not replace the medical UI on
8084 and does not connect to the NUC or physical hardware.

On this Mac the existing SSD-backed interpreter is
`/Volumes/HackathonDev/venvs/framesafe-learning/bin/python`; it can be used in
place of `uv run --extra learning python` without creating another environment.

## Retrieve the GPU checkpoint

With the Antioch 0.5.748 CLI authenticated to the Alloy hackathon organization:

```bash
antioch scenario download 3c678a8cf7d14cf8909e9b229fe8d71c \
  -o recordings/antioch-calibration-v2
mkdir -p recordings/calibration-gpu-v2
tar -xzf recordings/antioch-calibration-v2/calibration-evidence.gz \
  -C recordings/calibration-gpu-v2
```

The SDK's download-all command names this archive `calibration-evidence.gz`.
Download before the event's temporary Antioch access expires. The completed
training session was released after exporting its artifacts.

## Reproduce training and evaluate a frozen policy

```bash
uv run --extra learning python -m framesafe_learning.train \
  --steps 131072 --max-seconds 600 --device cpu \
  --contract experiments/calibration-v2.json --output recordings/new-training

uv run --extra learning python -m framesafe_learning.train \
  --policy policies/calibration-ppo-v2/policy.zip \
  --robots chain5 panda ur5e tidybot --episodes 40 --seed-start 30001 \
  --menagerie /absolute/path/to/mujoco_menagerie --output recordings/cross-robot
```

Each evaluation includes the fixed and information-gain baselines with the same
reset seeds. Traces, raw selected sensor/FK pairs and accepted mappings are
saved by the current evaluator. Four fixed validation poses and two reference
arrays are excluded from fitting. Approval needs maximum error below 3 mm;
an additional noiseless simulator-truth test audits false passes. The policy
cannot alter those tests. Noise samples are generated as observations are
requested, so different trajectories do not receive identical noise sequences.

For a **new robot**, declare its standalone MJCF, tool body/offset and arm hinge
joints using `experiments/custom-robot.example.json`, then evaluate unchanged
weights with `--adapter path/to/adapter.json` in place of `--robots`. Relative
model paths resolve against the adapter file. Relative MJCF include trees and
non-hinge joints need adapter work. Unsupported sensing modes are rejected.

## Run a bounded cloud experiment

The repository's `antioch.yaml` names a dedicated project, not the teammate's
stacking project. `Dockerfile.calibration` builds **in Antioch**, not on the Mac.

```bash
antioch scenario collect calibration_probe_learning
antioch scenario run calibration_probe_learning --set steps=131072 \
  --set max_seconds=600 --no-stream --detach --timeout 15m --queue-timeout 10m
```

Use the returned run ID to inspect logs and download artifacts. Actual CUDA is
required: the scenario fails rather than silently reporting CPU as GPU.
The first cloud attempt (`5aa11886eb9f457784fcb491dea945ba`) failed because
MuJoCo's split core bindings conflicted with the engine image. A forced
reinstall repaired the isolated session. The Dockerfile now performs that
repair and an import check so fresh builds reproduce it. The successful run
used the repaired session; its saved original image alone did not contain the
repair. No Isaac, ROS or Docker installation is needed locally.

## Evidence and limits

```bash
uv run --extra alloy --with mcap python scripts/calibration_evidence.py \
  recordings/calibration-gpu-v2/result.json --upload
```

Upload is explicit, non-overwriting, uses Keychain/environment credentials and
verifies a read-back listing. MCAP timestamps are export wall clock, not original
sensor acquisition times. Policy ZIPs remain downloadable Antioch artifacts;
the Alloy exporter sends JSON/MCAP only. No patient data or real-robot telemetry
is involved. AI tooling used for implementation: Codex. PPO is the learned
runtime component; no LLM fault classifier or clinical decision-maker is wired in.

Supported: fixed external synthetic 3D **position** sensing, isotropic units,
orthogonal frame mapping including reflections, known FK and marker geometry.
Marker visibility uses MuJoCo rays; reported positions are synthetic tracker
outputs, not RGB detections. The training adapter uses virtual marker sites
on a standoff and a 45 mm ray-end tolerance; its visibility is approximate,
not a validated optical tracker. The original medical tracker is unchanged.
Orientation/axis conventions may be physically
ambiguous even when the combined mapping is recovered.

Not supported: every robot/sensor automatically, eye-in-hand, camera intrinsics,
image detection, timing calibration, arbitrary nonlinear errors or physical
deployment. Collision checking samples seven configurations and ignores
pre-existing contact pairs; it is not a continuous safety guarantee. Joint
bounds are enforced kinematically, not by a validated hardware controller.
The current next bottleneck is recovery under partial visibility, not a lack
of GPU hours. Preserve the passing scripted fallback while investigating it.
