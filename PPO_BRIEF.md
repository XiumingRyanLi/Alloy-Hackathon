# PPO handoff: learned calibration probing

**Status: working simulation experiment; not promoted for deployment.**
Branch: `Akhil/ppo-calibration-brief`. All code and both small checkpoints are
included. No physical robot, medical device, real camera or patient data was used.

## What we did to PPO

We used **Stable-Baselines3 PPO**, not a new or modified PPO algorithm. We built
its calibration environment, robot adapters, observations, actions, reward,
validation and evaluation pipeline, then trained the policy from scratch.

The policy learns **which probe movement to try next**. It does not predict a
calibration matrix, perform image recognition, learn surgery or output torques.
A deterministic geometric solver estimates the mapping from the collected
sensor/FK pairs; separate checks accept or reject it.

- **Observation:** 45 fixed-size features describing Cartesian motion, sample
  coverage, sensor-change direction, visibility, age and action history. No
  robot identity, joint count, injected fault label or true camera transform.
- **Actions:** 45 mm moves along `+X/+Y/+Z/-X/-Y/-Z`, request validation, or pause.
  The adapter handles different joint counts through FK and damped IK.
- **Reward:** successful verified calibration, information gain and motion cost;
  penalties for unavailable measurements, rejected moves and failed validation.
- **Network/settings:** separate two-layer 64-unit policy/value MLPs; four
  environments; rollout 256 steps/environment; batch 256; six epochs/update;
  learning rate 0.0003; gamma 0.97; entropy coefficient 0.02; seed 41.
- **Training domain:** 12 randomized model instances across 4-, 6- and 7-joint
  serial arms. Camera pose, signed-axis permutations, metre/millimetre units,
  noise and faults vary per episode.

The first 32,768-step candidate selected coplanar movements and failed the
excitation check. We retained it as a failed experiment. The follow-up changed
only the training budget to **131,072 steps**. Success thresholds were unchanged.

## What actually ran

[Antioch run `3c678a8cf7d14cf8909e9b229fe8d71c`](https://console.antioch.com/scenarios/3c678a8cf7d14cf8909e9b229fe8d71c?org_id=org_HnzN6KJUhcYpReO2)
trained on an **NVIDIA RTX PRO 6000 Blackwell**, with CUDA verified. The
experiment took approximately 248 seconds inside the worker. It used MuJoCo
kinematic calibration in an Antioch GPU service, **not Isaac Lab dynamics**.
Artifacts were downloaded and the GPU session released. A prior cloud attempt
failed on MuJoCo split-binding installation; the Dockerfile records the repair.

The frozen policy was then tested without retraining on an unseen 5-joint arm
and native Menagerie **Panda, UR5e and TidyBot** models. Seeds 30001-30040 per
robot give 160 episodes: 112 nominal/occluder-labelled cases and 48 deliberately
stale/moved-reference cases that must not be approved.

| Investigator | Accepted nominal/occluder cases | Mean moves on successes | Audited false approvals |
| --- | ---: | ---: | ---: |
| Untrained checkpoint | 0/112 | n/a | 0 |
| Fixed routine | 97/112 | 9 | 0 |
| Information-gain heuristic | 95/112 | 5 | 0 |
| Trained PPO | 94/112 | 5 | 0 |

**Interpretation:** learning and cross-robot transfer were demonstrated, but
PPO did not beat the scripted controls on reliability. It was not promoted.
Five versus nine moves applies to successful calibrations, not an end-to-end
speedup claim. Zero observed false approvals is not a safety guarantee.

## What the 1.18 mm demo value means

The Panda demo with seed 30001 and `normal` scenario reproduced
`1.1810347807251556 mm` after five probe moves. This is the **maximum computed
validation disagreement** across four new tool poses and reference points.
The sensor inputs are synthetic 3D positions with added Gaussian noise
(0.277566 mm standard deviation in that case), not detections from rendered or
real camera images. It is not a measured physical-robot accuracy claim.

## Run it from this branch

Python 3.12 is required. From the repository root:

```bash
uv sync --extra learning

# Quick comparison without downloading robot meshes:
uv run --extra learning python -m framesafe_learning.train \
  --policy policies/calibration-ppo-v2/policy.zip --robots chain5 \
  --episodes 5 --seed-start 30001 --output recordings/ppo-smoke

# Full comparison, using an existing Menagerie checkout:
uv run --extra learning python -m framesafe_learning.train \
  --policy policies/calibration-ppo-v2/policy.zip \
  --robots chain5 panda ur5e tidybot --episodes 40 --seed-start 30001 \
  --menagerie /absolute/path/to/mujoco_menagerie --output recordings/ppo-eval

# Interactive browser bench:
uv run --extra learning python -m framesafe_learning.demo \
  --policy policies/calibration-ppo-v2/policy.zip \
  --menagerie /absolute/path/to/mujoco_menagerie --port 8090

# Tests:
uv run --extra learning python -m unittest discover -s tests -v
```

The bench is private at `http://127.0.0.1:8090`. Select a robot, investigator
and scenario, reset, then run or step. Orbit/pan/zoom are supported. This is
separate from the medical dashboard on 8084. Meshes are not vendored; evaluation
used Menagerie revision `526cc497b73413ecd990200b926be9357c6e6b26`.

## Where to look

| File/directory | Purpose |
| --- | --- |
| `framesafe_learning/train.py` | PPO settings, bounded training, frozen evaluation and promotion rule |
| `framesafe_learning/environment.py` | Observation/action/reward contract, fitting and held-out verification |
| `framesafe_learning/robot.py` | Robot-independent Cartesian interface and model adapters |
| `framesafe_learning/demo.py` | Live policy decisions in new simulated configurations |
| `sims/frame_diagnosis.py` | Reused orthogonal-similarity geometric solver |
| `cloud_scenarios/calibration.py`, `antioch.yaml`, `Dockerfile.calibration` | Actual cloud job definition |
| `experiments/calibration-v1.json`, `calibration-v2.json` | Experiment lineage and frozen criteria |
| `experiments/calibration-results.json` | Small measured-results summary |
| `experiments/calibration-crossrobot-episodes.csv` | All 640 strategy/episode rows behind the comparison |
| `policies/calibration-ppo-v2/` | GPU-trained and untrained checkpoints, version/provenance/SHA-256 manifest |
| `scripts/calibration_evidence.py` | Explicit JSON/MCAP export and non-overwriting Alloy upload |

Actual JSON/MCAP evidence is stored in Alloy under
`uploads/sdk-uploads/framesafe/runs/calibration-ae3f09b59bfe-crossrobot-30001/`.
Full raw logs remain in Alloy/Antioch and local ignored `recordings/`; no
credentials, caches or large simulation outputs are included in this branch.

## Limits and next work

This is **not arbitrary robot + arbitrary camera plug-and-play**. A new robot
needs a declared MJCF/tool/joint adapter. Supported sensing is fixed external
synthetic 3D position data with a global scale and orthogonal frame mapping.
Camera intrinsics, eye-in-hand, RGB/depth detection, timing calibration and
physical deployment are not implemented. Ray visibility is approximate (virtual
markers and 45 mm ray-end tolerance); collision checking is sampled and not
certified continuous collision detection.

Keep the scripted fallback. Investigate partial visibility and premature
stopping, compare against information gain, and require held-out reliability
before promotion. Do not claim universal or clinical calibration. Implementation
AI tool: Codex; runtime learning algorithm: PPO; no LLM safety authority.
