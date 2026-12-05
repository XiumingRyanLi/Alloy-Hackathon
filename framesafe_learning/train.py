"""Bounded PPO training, frozen comparisons and portable policy checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import uuid

import numpy as np

from .environment import CalibrationEnv, heuristic_action, ACTION_NAMES


FIXED = (0, 3, 1, 4, 2, 5, 0, 1, 2, 6)


def evaluate(policy, robots, episodes=40, seed_start=10001, menagerie=None, fault_mode="mixed",
             adapter_specs=None, reward_profile="baseline"):
    rows = []
    for robot in robots:
        env = CalibrationEnv(robots=[robot], menagerie=menagerie, robot_seed=101,
                             fault_mode=fault_mode, adapter_specs=adapter_specs,
                             reward_profile=reward_profile)
        for seed in range(seed_start, seed_start+episodes):
            obs, _ = env.reset(seed=seed)
            trace = []
            for step in range(18):
                if policy == "fixed":
                    action = FIXED[min(step, len(FIXED)-1)]
                elif policy == "information_gain":
                    action = heuristic_action(env)
                else:
                    action = int(policy.predict(obs, deterministic=True)[0])
                obs, reward, done, truncated, info = env.step(action)
                trace.append(dict(action=ACTION_NAMES[action], reward=reward,
                                  visible=env.visible, samples=len(env.known)))
                if done or truncated:
                    break
            rows.append(dict(seed=seed, fault_for_scoring_only=env.fault, **info, trace=trace))
            rows[-1]["sensor_points_native"] = [p.tolist() for p in env.sensor]
            rows[-1]["robot_fk_positions_m"] = [p.tolist() for p in env.known]
            rows[-1]["accepted_mapping"] = env.fit.matrix().tolist() if env.fit is not None else None
    successes = [r for r in rows if r["accepted"]]
    recoverable = [r for r in rows if r["fault_for_scoring_only"] in ("normal", "occluder")]
    return dict(episodes=len(rows), accepted=len(successes),
                recovery_rate=sum(r["accepted"] for r in recoverable)/max(1, len(recoverable)),
                acceptance_rate=len(successes)/max(1, len(rows)),
                mean_moves_all=float(np.mean([r["moves"] for r in rows])),
                mean_moves_success=float(np.mean([r["moves"] for r in successes])) if successes else None,
                oracle_false_passes=sum(r["oracle_false_pass"] for r in rows),
                joint_limit_violations=sum(r["joint_limit_violations"] for r in rows),
                collision_or_ik_rejections=sum(r["collision_or_ik_rejections"] for r in rows),
                rows=rows)


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False))


def run_training(output, steps=32768, max_seconds=600, device="cuda", episodes=40,
                 menagerie=None, eval_robots=("chain5",), seed=41,
                 contract_path="experiments/calibration-v1.json", reward_profile="baseline",
                 eval_seed_start=10001):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but unavailable; refusing to label CPU training as GPU training")
    torch.set_num_threads(2)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    contract = json.loads(Path(contract_path).read_text())
    run_id = "calibration-"+uuid.uuid4().hex[:12]
    started = time.monotonic()
    env = DummyVecEnv([lambda i=i: CalibrationEnv(robot_seed=23+i*11,
                      reward_profile=reward_profile) for i in range(4)])
    model = PPO("MlpPolicy", env, seed=seed, device=device, n_steps=256, batch_size=256,
                n_epochs=6, learning_rate=.0003, gamma=.97, ent_coef=.02,
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])), verbose=0)
    model.save(output/"untrained")
    baselines = {name: evaluate(name, eval_robots, episodes, seed_start=eval_seed_start,
                                menagerie=menagerie,
                                reward_profile=reward_profile)
                 for name in ("fixed", "information_gain")}
    baselines["untrained"] = evaluate(model, eval_robots, episodes,
                                      seed_start=eval_seed_start, menagerie=menagerie,
                                      reward_profile=reward_profile)
    save_json(output/"baselines.json", baselines)
    training_started = time.monotonic()

    class BudgetCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.completed = 0
            self.successes = 0
            self.last_print = 0

        def _on_step(self):
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    self.completed += 1
                    self.successes += int(info.get("accepted", False))
            if self.num_timesteps-self.last_print >= 2048:
                self.last_print = self.num_timesteps
                print(json.dumps(dict(event="training_progress", steps=self.num_timesteps,
                    episodes=self.completed, accepted=self.successes,
                    elapsed_s=round(time.monotonic()-training_started, 1))), flush=True)
                self.model.save(output/"checkpoint")
            return time.monotonic()-training_started < max_seconds

    callback = BudgetCallback()
    print(json.dumps(dict(event="training_started", run_id=run_id,
                         torch_device=str(model.device), cuda=torch.cuda.is_available(),
                         gpu=torch.cuda.get_device_name(0) if device=="cuda" else None)), flush=True)
    model.learn(total_timesteps=steps, callback=callback)
    model.save(output/"policy")
    candidate = evaluate(model, eval_robots, episodes, seed_start=eval_seed_start,
                         menagerie=menagerie,
                         reward_profile=reward_profile)
    baseline = baselines["fixed"]
    fixed_success = {(r["robot"], r["seed"]): r for r in baseline["rows"] if r["accepted"]}
    matched = [(fixed_success[(r["robot"], r["seed"])]["moves"], r["moves"])
               for r in candidate["rows"] if r["accepted"] and (r["robot"], r["seed"]) in fixed_success]
    reduction = (1-np.mean([b for _, b in matched])/np.mean([a for a, _ in matched])) if matched else None
    passed = (candidate["recovery_rate"] >= max(.8, baseline["recovery_rate"]) and
              candidate["oracle_false_passes"] == 0 and candidate["joint_limit_violations"] == 0 and
              reduction is not None and reduction >= .15)
    result = dict(run_id=run_id, simulation_only=True, backend="MuJoCo kinematic calibration",
                  torch_device=str(model.device), torch_version=torch.__version__,
                  gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,
                  reward_profile=reward_profile,
                  eval_seed_start=eval_seed_start,
                  actual_steps=model.num_timesteps, wall_seconds=time.monotonic()-started,
                  training_robot_families=["chain4", "chain6", "chain7"],
                  eval_robots=list(eval_robots), contract=contract,
                  matched_success_pairs=len(matched), matched_probe_reduction=reduction,
                  baseline_metrics=baseline, candidate_metrics=candidate,
                  information_gain_metrics=baselines["information_gain"],
                  untrained_metrics=baselines["untrained"],
                  decision="accept" if passed else "reject", promoted=bool(passed),
                  note="Learned experiment selection only. Not universal calibration, clinical validation, RGB vision or low-level control.")
    save_json(output/"result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in
                      ("contract", "baseline_metrics", "candidate_metrics", "information_gain_metrics", "untrained_metrics")}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="recordings/calibration-rl")
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=10001)
    parser.add_argument("--contract", default="experiments/calibration-v1.json")
    parser.add_argument("--menagerie")
    parser.add_argument("--robots", nargs="+", default=["chain5"])
    parser.add_argument("--policy", help="Evaluate an existing checkpoint without training")
    parser.add_argument("--adapter", action="append", default=[], help="Explicit MJCF adapter JSON for an unseen robot")
    parser.add_argument("--reward-profile", default="baseline")
    args = parser.parse_args()
    if args.policy:
        from .robot import load_adapter
        from stable_baselines3 import PPO
        adapters = dict(load_adapter(path) for path in args.adapter)
        robots = list(adapters) if adapters else args.robots
        model = PPO.load(args.policy, device=args.device)
        output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
        result = {name: evaluate(policy, robots, args.episodes, seed_start=args.seed_start,
                                 menagerie=args.menagerie, adapter_specs=adapters,
                                 reward_profile=args.reward_profile)
                  for name, policy in (("fixed", "fixed"), ("information_gain", "information_gain"), ("learned", model))}
        save_json(output/"cross_robot_evaluation.json", result)
        print(json.dumps({n: {k: v for k, v in r.items() if k != "rows"} for n, r in result.items()}))
    else:
        run_training(args.output, args.steps, args.max_seconds, args.device, args.episodes,
                     args.menagerie, tuple(args.robots), contract_path=args.contract,
                     reward_profile=args.reward_profile, eval_seed_start=args.seed_start)


if __name__ == "__main__":
    main()
