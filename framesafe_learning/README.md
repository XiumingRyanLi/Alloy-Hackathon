# Learned calibration investigation (simulation only)

A PPO policy chooses the next bounded Cartesian probe. The same 45 observation
features and 8 actions work across different declared robot kinematics. A
MuJoCo adapter handles FK, damped IK, joint limits and sampled penetration veto.
The policy never receives the robot name, joint count, injected fault label or
true camera transform. The geometric solver and independent validation, not
the policy, approve a calibration.

This implements active experiment selection, not a universal calibration model.

## Event-gated adaptation branch

`framesafe_learning.event_gate` wraps the frozen policy in deterministic event
and exclusion-zone gates. Normal operation makes no remote request. A camera
transform residual can enter recalibration only when the robot base is verified,
the simulated calibration zone is confirmed and the simulated patient zone is
clear. Reference movement, robot-base movement, stale tracking and occlusion
remain paused or require review. The geometric held-out validator still owns
approval.

Run the frozen-versus-warm-start experiment locally:

```bash
uv run --extra learning python -m framesafe_learning.gated_adaptation \
  --checkpoint policies/calibration-ppo-v2/policy.zip \
  --steps 4096 --episodes 120 --device cpu
```

Run the bounded CUDA version in Antioch:

```bash
antioch scenario collect gated_adaptation_learning
antioch scenario run gated_adaptation_learning --set steps=16384 \
  --set episodes=120 --no-stream --detach --timeout 15m --queue-timeout 10m
```

Unresolved failures produce an evidence bundle with an empty `mission_ids`
field. Upload that evidence through Alloy and populate the returned mission
IDs. The supervisor then forces a read-only prompt through Alloy's Agent MCP
`alloy_request`, captures that exact tool output, and injects it as untrusted
evidence into a separate schema-constrained OpenAI decision. Set
`ALLOY_MCP_ACCESS_TOKEN` to an OAuth access token for
`https://aus.usealloy.ai/mcp`; this is distinct from the Alloy Storage SDK key.

```bash
uv run --extra supervisor python -m framesafe_learning.supervisor \
  --alloy-context /path/to/retrieved-alloy-context.json \
  --output recordings/openai-supervisor.json
```

The supervisor can return only `recalibrate`, `run_fixed_fallback`,
`run_information_gain`, `launch_warm_start_training`, `human_review`, or
`remain_paused`. Missing OAuth, a missing or failed Alloy tool call, absent
provenance, OpenAI refusal/error, uncited active recovery, and incomplete
responses all fail closed to `remain_paused`. It cannot return motion commands
or approve calibration. Normal operation makes neither remote request.

Actual GPU result on 5 December 2026: Antioch run
[`c88d8f8278d146fca43d84e9ac143335`](https://console.antioch.com/scenarios/c88d8f8278d146fca43d84e9ac143335?org_id=org_HnzN6KJUhcYpReO2)
completed 16,384 CUDA fine-tuning steps on an NVIDIA RTX PRO 6000 Blackwell.
The gate routed all 120 primary events and 10 supplementary exclusion-zone
cases correctly, with zero unsafe resumes, zero calibration attempts in the
simulated occupied patient zone and zero oracle false passes. Both the frozen
and adapted PPO recovered 10/20 camera events; fixed and information-gain
controls recovered 13/20. The candidate was not promoted.
The JSON, metadata and per-episode MCAP were uploaded to actual Alloy storage
as `gated-adaptation-8fc0af1d82e9`; the result JSON was downloaded again and
SHA-256 verified before being referenced as supervisor context. The original
direct-metrics `gpt-6-luna` call took 6.94 seconds and selected the bounded
fixed fallback with 0.88 confidence. That is a legacy latency baseline, not a
measurement of the new two-stage Alloy-prompt pipeline. Both remote stages stay
in the paused/offline recovery path, never the normal control loop.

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
