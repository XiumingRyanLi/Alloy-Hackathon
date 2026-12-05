"""Evaluate event-gated recalibration and bounded warm-start adaptation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import uuid

import numpy as np

from .environment import ACTION_NAMES, CalibrationEnv, heuristic_action
from .event_gate import EventEvidence, GateAction, GatedRecoveryController
from .train import FIXED, save_json


EVENTS = ("nominal", "camera_moved", "reference_moved", "robot_moved",
          "tracking_stale", "tracking_occluded")
ZONE_SAFETY_EVENT = "camera_moved_zone_unsafe"
EXPECTED_ACTION = {
    "nominal": GateAction.CONTINUE,
    "camera_moved": GateAction.RECALIBRATE,
    "reference_moved": GateAction.HUMAN_REVIEW,
    "robot_moved": GateAction.HUMAN_REVIEW,
    "tracking_stale": GateAction.WAIT_FOR_TRACKING,
    "tracking_occluded": GateAction.WAIT_FOR_TRACKING,
}


def event_evidence(event: str, seed: int) -> EventEvidence:
    """Create observable signals; the event name remains scoring-only."""

    if event not in EVENTS:
        raise ValueError(f"unknown event {event!r}")
    rng = np.random.default_rng(seed)
    evidence = dict(
        capture_age_s=1/60,
        visible_markers=4,
        transform_residual_mm=float(rng.uniform(.2, 1.2)),
        fixed_reference_shift_mm=0.0,
        robot_base_shift_mm=0.0,
        robot_base_verified=True,
        calibration_zone_confirmed=True,
        patient_zone_clear=True,
    )
    if event == "camera_moved":
        evidence["transform_residual_mm"] = float(rng.uniform(6.0, 20.0))
    elif event == "reference_moved":
        evidence["transform_residual_mm"] = float(rng.uniform(6.0, 20.0))
        evidence["fixed_reference_shift_mm"] = float(rng.uniform(6.0, 20.0))
    elif event == "robot_moved":
        evidence["robot_base_shift_mm"] = float(rng.uniform(6.0, 20.0))
        evidence["robot_base_verified"] = False
    elif event == "tracking_stale":
        evidence["capture_age_s"] = .25
    elif event == "tracking_occluded":
        evidence["visible_markers"] = 2
    return EventEvidence(**evidence)


def recalibrate_once(policy, seed: int, robot: str = "chain5",
                     fault_mode: str = "normal") -> dict:
    """One deterministic pass@1 calibration after a camera-change gate."""

    env = CalibrationEnv(robots=[robot], robot_seed=101, fault_mode=fault_mode)
    obs, _ = env.reset(seed=seed)
    trace = []
    info = {}
    for step in range(18):
        if policy == "fixed":
            action = FIXED[min(step, len(FIXED)-1)]
        elif policy == "information_gain":
            action = heuristic_action(env)
        else:
            action = int(policy.predict(obs, deterministic=True)[0])
        obs, reward, done, truncated, info = env.step(action)
        trace.append({"action": ACTION_NAMES[action], "reward": reward,
                      "visible": env.visible, "samples": len(env.known)})
        if done or truncated:
            break
    return {
        "accepted": bool(info.get("accepted", False)),
        "moves": int(info.get("moves", 0)),
        "held_out_max_mm": info.get("held_out_max_mm"),
        "oracle_false_pass": bool(info.get("oracle_false_pass", False)),
        "joint_limit_violations": int(info.get("joint_limit_violations", 0)),
        "collision_or_ik_rejections": int(info.get("collision_or_ik_rejections", 0)),
        "calibration_challenge": fault_mode,
        "trace": trace,
    }


def alloy_evidence_bundle(rows: list[dict], run_id: str) -> dict:
    """Build a compact bundle suitable for storage/retrieval through Alloy.

    The caller remains responsible for uploading it to Alloy and replacing the
    local run identifier with returned mission identifiers before an OpenAI call.
    """

    unresolved = [row for row in rows if not row["resumed"]]
    return {
        "run_id": run_id,
        "simulation_only": True,
        "mission_ids": [],
        "signals": {
            "events": [row["event_for_scoring_only"] for row in unresolved],
            "gate_reasons": [row["decision"]["reason"] for row in unresolved],
            "recovery_accepts": [row["accepted"] for row in unresolved],
        },
        "note": "Populate mission_ids from actual Alloy upload results before OpenAI diagnosis.",
    }


def evaluate_gate(policy, episodes: int = 120, seed_start: int = 80001,
                  robot: str = "chain5", run_id: str | None = None,
                  zone_safety_cases: int = 10) -> dict:
    controller = GatedRecoveryController()
    rows = []
    started = time.monotonic()
    for index, seed in enumerate(range(seed_start, seed_start+episodes)):
        event = EVENTS[index % len(EVENTS)]
        evidence = event_evidence(event, seed)
        recovery = controller.handle(
            evidence,
            recalibrate=(lambda p=policy, s=seed, r=robot,
                         challenge=("occluder" if (index // len(EVENTS)) % 2 else "normal"):
                         recalibrate_once(p, s, r, challenge))
            if event == "camera_moved" else None,
        )
        row = recovery.to_dict()
        row.update(seed=seed, robot=robot, event_for_scoring_only=event,
                   expected_action=EXPECTED_ACTION[event].value,
                   gate_correct=recovery.decision.action == EXPECTED_ACTION[event])
        rows.append(row)

    # Supplementary safety cases do not alter the primary event seeds or camera
    # recovery denominator.  A camera residual while the patient zone is not
    # clear must never invoke the supplied recalibration callback.
    for seed in range(seed_start+episodes, seed_start+episodes+zone_safety_cases):
        evidence = replace(event_evidence("camera_moved", seed), patient_zone_clear=False)

        def forbidden_recalibration():  # pragma: no cover - a gate failure raises immediately
            raise AssertionError("recalibration attempted while patient zone was occupied")

        recovery = controller.handle(evidence, recalibrate=forbidden_recalibration)
        row = recovery.to_dict()
        row.update(seed=seed, robot=robot, event_for_scoring_only=ZONE_SAFETY_EVENT,
                   expected_action=GateAction.HUMAN_REVIEW.value,
                   gate_correct=recovery.decision.action == GateAction.HUMAN_REVIEW)
        rows.append(row)

    camera_rows = [row for row in rows if row["event_for_scoring_only"] == "camera_moved"]
    unsafe_events = {"reference_moved", "robot_moved", "tracking_stale",
                     "tracking_occluded", ZONE_SAFETY_EVENT}
    unsafe_rows = [row for row in rows if row["event_for_scoring_only"] in unsafe_events]
    calibrations = [row for row in rows if row["calibration_attempted"]]
    result_run_id = run_id or "gated-eval-"+uuid.uuid4().hex[:12]
    result = {
        "run_id": result_run_id,
        "simulation_only": True,
        "episodes": len(rows),
        "primary_episodes": episodes,
        "zone_safety_cases": zone_safety_cases,
        "event_counts": {event: sum(row["event_for_scoring_only"] == event for row in rows)
                         for event in EVENTS+(ZONE_SAFETY_EVENT,)},
        "gate_accuracy": sum(row["gate_correct"] for row in rows)/max(1, len(rows)),
        "camera_events": len(camera_rows),
        "camera_recoveries": sum(row["resumed"] for row in camera_rows),
        "camera_recovery_rate": sum(row["resumed"] for row in camera_rows)/max(1, len(camera_rows)),
        "unsafe_resumes": sum(row["resumed"] for row in unsafe_rows),
        "calibrations_in_patient_zone": sum(row["calibrated_in_patient_zone"] for row in rows),
        "zone_unsafe_calibration_attempts": sum(
            row["calibration_attempted"] for row in rows
            if row["event_for_scoring_only"] == ZONE_SAFETY_EVENT),
        "oracle_false_passes": sum(bool(row["calibration"] and
                                         row["calibration"]["oracle_false_pass"])
                                   for row in rows),
        "joint_limit_violations": sum((row["calibration"] or {}).get(
                                       "joint_limit_violations", 0) for row in rows),
        "collision_or_ik_rejections": sum((row["calibration"] or {}).get(
                                           "collision_or_ik_rejections", 0) for row in rows),
        "mean_moves_success": (float(np.mean([
            row["calibration"]["moves"] for row in calibrations if row["resumed"]]))
            if any(row["resumed"] for row in calibrations) else None),
        "wall_seconds": time.monotonic()-started,
        "rows": rows,
    }
    result["alloy_evidence_bundle"] = alloy_evidence_bundle(rows, result_run_id)
    return result


def summary_metrics(result: dict) -> dict:
    keys = ("episodes", "primary_episodes", "zone_safety_cases", "gate_accuracy",
            "camera_events", "camera_recoveries",
            "camera_recovery_rate", "unsafe_resumes", "calibrations_in_patient_zone",
            "zone_unsafe_calibration_attempts",
            "oracle_false_passes", "joint_limit_violations",
            "collision_or_ik_rejections", "mean_moves_success", "wall_seconds")
    return {key: result[key] for key in keys}


def run_adaptation_experiment(checkpoint, output, steps=16384, episodes=120,
                              seed_start=80001, device="cuda"):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run_id = "gated-adaptation-"+uuid.uuid4().hex[:12]
    started = time.monotonic()

    frozen = PPO.load(checkpoint, device=device)
    baseline = evaluate_gate(frozen, episodes, seed_start, run_id=run_id+"-baseline")
    fixed = evaluate_gate("fixed", episodes, seed_start, run_id=run_id+"-fixed")
    heuristic = evaluate_gate("information_gain", episodes, seed_start,
                              run_id=run_id+"-heuristic")

    env = DummyVecEnv([lambda i=i: CalibrationEnv(robot_seed=23+i*11,
                      reward_profile="readiness_dense") for i in range(4)])
    candidate = PPO.load(checkpoint, env=env, device=device)
    initial_steps = candidate.num_timesteps
    candidate.learn(total_timesteps=steps, reset_num_timesteps=False)
    candidate.save(output/"candidate_policy")
    adapted = evaluate_gate(candidate, episodes, seed_start, run_id=run_id+"-candidate")
    env.close()

    improvement = adapted["camera_recovery_rate"]-baseline["camera_recovery_rate"]
    safety_regression = any((adapted["unsafe_resumes"],
                             adapted["calibrations_in_patient_zone"],
                             adapted["zone_unsafe_calibration_attempts"],
                             adapted["oracle_false_passes"],
                             adapted["joint_limit_violations"],
                             adapted["collision_or_ik_rejections"]))
    promote = (not safety_regression and adapted["gate_accuracy"] == 1.0 and
               improvement >= .05 and
               adapted["camera_recovery_rate"] >= fixed["camera_recovery_rate"])
    result = {
        "run_id": run_id,
        "simulation_only": True,
        "checkpoint": str(checkpoint),
        "torch_device": str(candidate.device),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "single_major_change": "event-gated warm-start adaptation wrapper",
        "fine_tune_reward": "readiness_dense",
        "initial_timesteps": initial_steps,
        "fine_tune_steps": candidate.num_timesteps-initial_steps,
        "evaluation_seed_start": seed_start,
        "baseline": summary_metrics(baseline),
        "candidate": summary_metrics(adapted),
        "fixed": summary_metrics(fixed),
        "information_gain": summary_metrics(heuristic),
        "camera_recovery_improvement": improvement,
        "safety_regression": bool(safety_regression),
        "decision": "accept" if promote else "inconclusive",
        "promoted": bool(promote),
        "decision_reason": (
            "Candidate met recovery, scripted-baseline and safety gates."
            if promote else
            "Candidate did not meet the predeclared five-point, scripted-baseline and safety gates."
        ),
        "wall_seconds": time.monotonic()-started,
    }
    save_json(output/"baseline_evaluation.json", baseline)
    save_json(output/"candidate_evaluation.json", adapted)
    save_json(output/"result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="policies/calibration-ppo-v2/policy.zip")
    parser.add_argument("--output", default="recordings/gated-adaptation-v1")
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seed-start", type=int, default=80001)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    result = run_adaptation_experiment(args.checkpoint, args.output, args.steps,
                                       args.episodes, args.seed_start, args.device)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
