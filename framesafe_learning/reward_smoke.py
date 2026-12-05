"""Controlled short PPO comparison across reward-shaping profiles."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from .environment import REWARD_PROFILES
from .train import run_training, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="recordings/reward-smoke-v1")
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=60001)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results = {}
    for profile in REWARD_PROFILES:
        result = run_training(
            output/profile,
            steps=args.steps,
            max_seconds=300,
            device=args.device,
            episodes=args.episodes,
            eval_robots=("chain5",),
            seed=41,
            contract_path="experiments/calibration-v2.json",
            reward_profile=profile,
            eval_seed_start=args.seed_start,
        )
        candidate = result["candidate_metrics"]
        results[profile] = {
            "run_id": result["run_id"],
            "actual_steps": result["actual_steps"],
            "recovery_rate": candidate["recovery_rate"],
            "accepted": candidate["accepted"],
            "mean_moves_success": candidate["mean_moves_success"],
            "oracle_false_passes": candidate["oracle_false_passes"],
            "joint_limit_violations": candidate["joint_limit_violations"],
            "collision_or_ik_rejections": candidate["collision_or_ik_rejections"],
        }

    summary = {
        "experiment": "reward-smoke-v1",
        "simulation_only": True,
        "single_major_change": "reward shaping profile",
        "training_steps_per_profile": args.steps,
        "ppo_seed": 41,
        "evaluation_seed_start": args.seed_start,
        "evaluation_episodes_per_profile": args.episodes,
        "training_robots": ["chain4", "chain6", "chain7"],
        "evaluation_robots": ["chain5"],
        "success_geometry": "calibration-v2 unchanged",
        "wall_seconds": time.monotonic()-started,
        "results": results,
    }
    save_json(output/"summary.json", summary)
    print(output/"summary.json")


if __name__ == "__main__":
    main()
