# FrameSafe project context

Read this file before designing, coding, testing, or pitching the project.

## Product

### Implemented learning experiment (5 December 2026)

See `framesafe_learning/README.md` and `experiments/calibration-results.json`.
An experimental PPO next-probe selector has now trained for 131072 steps on
an actual Antioch GPU and been evaluated unchanged on four unseen robot
configurations. Alloy holds real JSON/MCAP experiment evidence. This does not
mean every item in the original MVP below is complete. Policy promotion is
withheld because recovery reliability did not match the scripted baseline.
The live learning bench is separate from the medical dashboard and remains
simulation-only. Do not present it as universal calibration or clinical safety.

FrameSafe is an AI-assisted, simulation-tested commissioning, calibration, and
recovery tool for robot-sensor integrations. It actively discovers how a robot
and sensor relate, then verifies that they agree about units, coordinate frames,
timing, calibration, and failure behaviour before the simulated robot is
allowed to act.

The current live MuJoCo demo uses the standard Menagerie Stanford TidyBot and
RealSense D435i models, following the user's model selection. Earlier SO-101
references below describe the original MVP consumer; the same calibration
contract now applies to TidyBot. Camera observations are synthetic positions,
not rendered RGB/depth detections. Do not connect, calibrate, torque-enable,
or command the physical SO-101.

## Configuration and commissioning workflow

FrameSafe covers the technical configuration step, not only runtime monitoring.
Its job is to turn a newly connected or changed robot-sensor pair into a tested,
versioned, and explicitly approved configuration before simulated motion begins.

1. **Declare:** create a Device Contract for the robot, sensor, expected units,
   coordinate-frame names, axis conventions, quaternion order, update rate,
   freshness limit, visibility requirements, and allowed recovery actions.
2. **Map:** define the transform chain between sensor, camera, fixed reference,
   robot base, tool, and target. Check that every required transform exists and
   that the graph has no ambiguous or contradictory paths.
3. **Calibrate:** ingest calibration results and provenance. FrameSafe records
   them and checks residuals and expiry; it does not invent or silently alter a
   clinical calibration.
4. **Validate:** replay normal motion and inject semantic faults in Antioch to
   prove that valid data reaches the simulated controller and invalid or
   unverifiable data is stopped.
5. **Approve:** freeze the Device Contract, calibration evidence, policy
   version, and test results in Alloy. Only an approved configuration may enter
   the simulated `follow` state. Any material change forces revalidation.

The minimal UI should therefore show a configuration checklist and a clear
state machine: `UNCONFIGURED -> TESTING -> APPROVED -> ACTIVE`, with
`REVALIDATE` and `PAUSED` recovery states. The AI may draft fields, explain
failures, and propose tests, but deterministic checks and a human approval are
the authority.

For the medical story, this corresponds to a narrow part of the work performed
around robotic cases: equipment readiness, system setup, tracking-array and
camera visibility, registration evidence, technical troubleshooting, and case
documentation. It does not replace patient positioning, implant planning,
registration performed under the product workflow, sterile technique, surgeon
judgment, or the accountable clinical specialist.

## Active calibration and adaptation

FrameSafe must not assume that the engineer already knows the robot-to-sensor
transform. In calibration mode it performs **active system identification** in
simulation:

1. Move the simulated robot through a small set of safe, informative probe
   motions such as positive/negative translation and rotation on several axes.
2. Record joint state, forward-kinematic tool pose, sensor observation,
   timestamp, visibility, and confidence for every motion.
3. Infer basic interface semantics: unit scale, axis permutation and sign,
   handedness, latency, and whether the camera behaves as eye-in-hand or
   eye-to-hand.
4. Use a deterministic geometric solver to estimate the camera-to-robot or
   hand-eye transform and report residual error and observability.
5. Test the result on held-out motions that were not used during fitting.
6. Approve the calibration only if residuals, coverage, freshness, and held-out
   prediction errors satisfy the Device Contract.

The simple intuition is: command `+X`, observe what changes in sensor space,
then repeat across enough independent translations and rotations to identify
the full relationship. One leftward motion is useful evidence but is not enough
to determine a six-degree-of-freedom transform.

The learning component should improve **which diagnostic motion or test to run
next**, classify likely interface/configuration faults, and select a safe
recovery. It must not hallucinate a transform and bypass geometric validation.
Deterministic estimation and held-out checks remain the approval authority.

Train and evaluate across randomized simulated configurations:

- fixed external camera (eye-to-hand) and wrist camera (eye-in-hand);
- randomized camera pose and robot placement;
- metres, millimetres, and incorrect scale;
- swapped, reversed, or left-handed axes;
- quaternion-order and transform-direction errors;
- latency, clock offset, dropped and reordered samples;
- observation noise, outliers, and temporary occlusion;
- camera movement after calibration;
- fixed-reference movement;
- insufficient or degenerate calibration motions.

This is how FrameSafe becomes adaptable without claiming universal plug-and-play
support: a new adapter supplies observations and capabilities, the active
commissioning routine identifies the relationship, and the same evidence and
validation protocol decides whether that configuration is usable.

## Bottleneck

Robotics teams lack a fast, repeatable way to prove that a new or changed sensor
integration is interpreted correctly by the robot. A sensor can remain connected
and stream plausible data while silently using the wrong units, transform,
quaternion order, timestamp, or reference frame.

Today a robotics integration engineer or clinical product specialist must
manually validate and troubleshoot these conditions. Existing protocols move
data; successful transport does not prove that the receiving robot understands
the data or fails safely.

## Origin

The problem comes from Akhil's thesis experience integrating an Omron mobile
manipulator with an NDI Polaris Vega optical tracker. The difficult work was
making two systems agree about transformations, timing, calibration, tracking
quality, and recovery after camera or reference movement.

Robotic surgery is the high-impact future application. The hackathon prototype
is a generic robotics research tool, not a medical device and not for clinical
use.

## Novelty

Do not claim that FrameSafe invents interoperability. ROS, OpenIGTLink, PLUS,
and IEEE 11073 SDC already address device communication and calibration.

FrameSafe's novel core is **semantic fuzz testing for embodied interfaces**.
It deliberately injects plausible integration mistakes and observes the
downstream robot response:

- metres versus millimetres;
- reversed axes or handedness;
- quaternion ordering;
- stale, delayed, dropped, or reordered samples;
- temporary occlusion;
- recoverable camera movement;
- invalid movement of a fixed reference;
- plausible but incorrect transform chains.

The defensible claim is:

> Existing tools connect robots and sensors. FrameSafe attacks the meaning of
> that connection and proves the downstream response before deployment.

## Sense-think-act-learn loop

1. **Sense:** ingest target pose, timestamp age, visibility, confidence,
   transform residuals, and reference movement.
2. **Think:** a small learned response policy proposes `follow`, `revalidate`,
   or `pause`; deterministic safety invariants may always override it.
3. **Act:** the simulated SO-101 follows valid data, revalidates a recoverable
   camera change, or pauses.
4. **Observe:** record task outcome and safety results.
5. **Learn:** store the episode in Alloy, compile a novel failure into an
   Antioch scenario, retrain the response policy, and evaluate it on frozen
   held-out scenarios.
6. **Promote or reject:** accept an updated policy only when held-out diagnosis
   or recovery improves without increasing unsafe false passes.

This is a real training/evaluation loop. It does not require a large RL model or
online learning on physical hardware.

## Sponsor responsibilities

### Alloy

The evidence and operational-memory layer:

- Device Contract and policy versions;
- raw and normalized telemetry;
- fault label and relevant time window;
- baseline and candidate actions;
- task and safety outcomes;
- incident-to-regression-test history.

Use actual Alloy records. Do not build a local imitation and call it Alloy.

### Antioch

The simulation and evaluation layer:

- SO-101 digital twin;
- target, camera, and fixed reference;
- normal and fault-injected scenarios;
- training episodes and frozen held-out evaluation;
- rendered run evidence.

Show more than waypoint playback: sensed integration state must change the
robot's action.

### OpenAI

The reasoning assistant:

- draft a Device Contract from documentation;
- explain evidence behind a failed invariant;
- propose a labelled regression scenario;
- produce a concise operator report.

OpenAI is not the safety authority and must not generate raw torque commands.

### Deterministic runtime

- enforce units, freshness, bounds, visibility, and transform invariants;
- block unapproved configurations;
- execute only defined recovery actions;
- fail closed when validity cannot be proven.

## Hackathon MVP

Build one complete vertical slice:

- one simulated SO-101 consumer;
- one synthetic pose stream;
- one replayed Polaris-style stream;
- an optional webcam/ArUco stream only after the synthetic loop works;
- one Device Contract schema;
- one deterministic safety gate;
- one small learned fault classifier / response-policy selector;
- five seeded fault cases;
- one frozen held-out evaluation set;
- one visible before-and-after learning example;
- one actual Alloy evidence path;
- one actual Antioch evaluation path;
- one OpenAI diagnosis/report;
- one minimal preflight interface.

The primary live demo should also include one compact active-calibration run:
start from an unknown simulated camera transform, collect several probe poses,
solve the transform, reject an under-excited attempt, and pass a held-out motion
after sufficient observations.

Priority faults:

1. millimetres interpreted as metres;
2. stale timestamp or excess latency;
3. temporary tracking occlusion;
4. camera movement with a visible fixed base reference;
5. camera or reference movement that cannot be independently verified.

## Learning proof

The live demo must show more than logging:

1. The baseline policy encounters an unseen recoverable camera movement and
   safely pauses with low confidence.
2. Alloy stores the failed/unknown episode and evidence.
3. The episode is labelled and added as an Antioch scenario.
4. The response policy is retrained.
5. A held-out camera movement is correctly recognized.
6. FrameSafe revalidates and resumes while unsafe false passes remain zero.

## Definition of done

- Valid tracking visibly changes the simulated SO-101 response.
- All five seeded faults produce repeatable results.
- Invalid data never reaches the robot controller.
- Baseline and learned-policy episodes are stored in Alloy.
- Training or evaluation runs in Antioch.
- The held-out before/after result is measurable.
- The OpenAI report cites structured evidence rather than inventing causes.
- One command launches the local demo.
- The README lists all AI tools and clearly labels mocked components.
- A three-minute video and rehearsed live demo are ready before submission.

## Metrics

Report only measured results:

- seeded faults detected / attempted;
- unsafe downstream command count;
- false-pass count;
- held-out classification accuracy before and after learning;
- preflight duration;
- time from fault injection to diagnosis;
- time from recoverable camera movement to validated resume;
- number of actual Alloy records and Antioch scenarios.

Do not change success criteria after viewing the results.

## Claim discipline

Do not claim:

- hospitals go from 3 surgeries per day to 90;
- setup is 70% faster without a measured matched baseline;
- FrameSafe replaces surgeons or clinical specialists;
- the prototype is clinically safe or medically approved;
- patient outcomes improve;
- every robot and sensor is supported.

Acceptable wording:

- "FrameSafe targets repeatable technical checks within setup and recovery."
- "In our prototype, FrameSafe detected X of Y seeded faults."
- "Our measured preflight took X seconds versus Y seconds for the same manual
  test."
- "We hypothesize that evidence-backed preflight could reduce routine
  specialist interventions; clinical validation is future work."

## Non-goals

- no physical SO-101;
- no patient data;
- no surgical robot connection;
- no clinical decision-making;
- no sim-to-real transfer during the hackathon;
- no new communications protocol;
- no general adapter marketplace;
- no large RL comparison;
- no rebuilding ROS, OpenIGTLink, PLUS, Alloy, or Antioch.

## Submission line

> FrameSafe turns robot-sensor integration from specialist guesswork into an
> AI-assisted, simulation-tested, evidence-approved preflight process.

## Stage close

> Robots can tell when a sensor disconnects, but not always when a connected
> sensor is confidently wrong. Protocols move data. FrameSafe proves it still
> means what the robot thinks it means.
