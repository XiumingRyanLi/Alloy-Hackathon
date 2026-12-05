"""Warm-start reward ablations from one frozen PPO checkpoint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from .environment import CalibrationEnv
from .train import evaluate, save_json


CANDIDATES = ("sample_dense", "information_dense", "excitation_dense", "readiness_dense")


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(result):
    return {key: result[key] for key in (
        "episodes", "accepted", "recovery_rate", "acceptance_rate",
        "mean_moves_all", "mean_moves_success", "oracle_false_passes",
        "joint_limit_violations", "collision_or_ik_rejections")}


class EpisodeCounter(BaseCallback):
    def __init__(self):
        super().__init__()
        self.completed = 0
        self.accepted = 0

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.completed += 1
                self.accepted += int(info.get("accepted", False))
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="recordings/reward-finetune-v1")
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=70001)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    frozen = PPO.load(checkpoint, device=args.device)
    baseline = evaluate(frozen, ("chain5",), args.episodes,
                        seed_start=args.seed_start, reward_profile="baseline")
    fixed = evaluate("fixed", ("chain5",), args.episodes,
                     seed_start=args.seed_start, reward_profile="baseline")
    heuristic = evaluate("information_gain", ("chain5",), args.episodes,
                         seed_start=args.seed_start, reward_profile="baseline")

    candidates = {}
    for profile in CANDIDATES:
        env = DummyVecEnv([lambda i=i, p=profile: CalibrationEnv(
            robot_seed=23+i*11, reward_profile=p) for i in range(4)])
        model = PPO.load(checkpoint, env=env, device=args.device)
        initial_steps = model.num_timesteps
        counter = EpisodeCounter()
        model.learn(total_timesteps=args.steps, callback=counter, reset_num_timesteps=False)
        model.save(output/profile/"policy")
        result = evaluate(model, ("chain5",), args.episodes,
                          seed_start=args.seed_start, reward_profile=profile)
        save_json(output/profile/"evaluation.json", result)
        candidates[profile] = {
            "initial_timesteps": initial_steps,
            "fine_tune_steps": model.num_timesteps-initial_steps,
            "training_episodes": counter.completed,
            "training_accepts": counter.accepted,
            **metrics(result),
        }
        env.close()

    best_profile = max(candidates, key=lambda name: candidates[name]["recovery_rate"])
    best = candidates[best_profile]
    improvement = best["recovery_rate"]-baseline["recovery_rate"]
    safety_regression = bool(best["oracle_false_passes"] or
                             best["joint_limit_violations"] > baseline["joint_limit_violations"])
    accepted = (not safety_regression and improvement >= .05 and
                best["recovery_rate"] >= fixed["recovery_rate"])

    summary = {
        "experiment": "reward-finetune-v1",
        "simulation_only": True,
        "single_major_change": "reward shaping during warm-start fine-tuning",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
        "device": args.device,
        "fine_tune_steps_per_candidate": args.steps,
        "evaluation_seed_start": args.seed_start,
        "evaluation_episodes": args.episodes,
        "training_robots": ["chain4", "chain6", "chain7"],
        "evaluation_robot": "chain5",
        "success_geometry": "calibration-v2 unchanged",
        "baseline": metrics(baseline),
        "fixed": metrics(fixed),
        "information_gain": metrics(heuristic),
        "candidates": candidates,
        "best_candidate": best_profile,
        "best_recovery_improvement": improvement,
        "safety_regression": safety_regression,
        "decision": "accept" if accepted else "inconclusive",
        "decision_reason": ("Met the improvement, scripted-baseline and safety criteria."
                            if accepted else
                            "No candidate met the predeclared 5-point improvement and "
                            "scripted-baseline criteria without a safety regression."),
        "wall_seconds": time.monotonic()-started,
    }
    save_json(output/"summary.json", summary)
    print(output/"summary.json")


if __name__ == "__main__":
    main()
