# FrameSafe project context

Read this file before designing, coding, testing, or pitching the project.

## Product

FrameSafe is an AI-assisted, simulation-tested preflight and recovery tool for
robot-sensor integrations. It verifies that a robot and tracking sensor agree
about units, coordinate frames, timing, calibration, and failure behaviour
before the simulated robot is allowed to act.

The hackathon implementation uses only an SO-101 digital twin. Do not connect,
calibrate, torque-enable, or command the physical SO-101.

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
