"""Train the probe policy across randomised robots and cameras, benchmark it, export to Alloy.

    python -m framesafe_learn.train                       # train + evaluate, procedural arms
    python -m framesafe_learn.train --menagerie           # also evaluate on TidyBot, Panda, UR5e
    python -m framesafe_learn.train --upload              # push the run folder to Alloy Storage

Training is reinforcement learning by policy search: the cross-entropy method
optimises the 10 policy weights for episode return (accepted calibrations minus
moves spent). Training uses procedural 4-, 6- and 7-joint arms; evaluation uses
arms it never trained on (5 joints, new link lengths) and, optionally, the
team's Menagerie robots. Simulation only.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np

from .env import CalibrationEnv
from .policy import (N_PARAMS, FixedEarlyPolicy, FixedPolicy, InformationGainPolicy, JointRandomPolicy, LinearPolicy,
                     row, run_episode, summarise)
from .robots import chain_rig, menagerie_rig

TRAIN_FAMILIES = (4, 6, 7)
HELDOUT_FAMILY = 5
TRAIN_SEED, EVAL_SEED = 1, 10001
# Written before the first evaluation run; unchanged afterwards.
PROMOTION = dict(min_acceptance_vs_fixed=-0.025, min_move_reduction=0.15, max_oracle_false_passes=0)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def episode_return(ep):
    return 6.0 * ep.accepted - 0.3 * ep.moves - 0.5 * ep.validations


def train(iterations=20, population=32, elites=6, episodes=24, seed=TRAIN_SEED, log=print):
    rng = np.random.default_rng(seed)
    envs = [CalibrationEnv(chain_rig(dof, 100 * dof + k)) for dof in TRAIN_FAMILIES for k in range(3)]
    mean = np.zeros(N_PARAMS)
    mean[0], mean[4], mean[9] = 1.0, 0.0, -1.0  # start near "maximise gain, rarely validate"
    std = np.full(N_PARAMS, 1.0)
    history, best = [], (-np.inf, mean.copy())
    for it in range(iterations):
        seeds = rng.integers(0, 2**31, episodes)
        candidates = mean + std * rng.standard_normal((population, N_PARAMS))
        scores = np.empty(population)
        for i, theta in enumerate(candidates):
            policy = LinearPolicy(theta)
            total = 0.0
            for e, s in enumerate(seeds):  # common random numbers across candidates
                ep, _ = run_episode(envs[e % len(envs)], policy, int(s))
                total += episode_return(ep)
            scores[i] = total / episodes
        order = np.argsort(scores)[::-1]
        elite = candidates[order[:elites]]
        mean, std = elite.mean(0), elite.std(0) + 0.05
        if scores[order[0]] > best[0]:
            best = (float(scores[order[0]]), candidates[order[0]].copy())
        history.append(dict(iteration=it, best=float(scores[order[0]]), mean=float(scores.mean()),
                            elite_mean=float(scores[order[:elites]].mean())))
        log(json.dumps(dict(event="training_progress", **history[-1])))
    return LinearPolicy(mean), history


def evaluate(policies, robots, episodes, log=print):
    rows = {p.name: [] for p in policies}
    for robot_name, env in robots:
        for p in policies:
            for s in range(episodes):
                ep, _ = run_episode(env, p, EVAL_SEED + s)
                rows[p.name].append(row(env, ep, robot_name))
        log(json.dumps(dict(event="evaluated", robot=robot_name)))
    return rows


def compare(rows):
    """Paired comparison with the fixed sweep on the same seeds and robots."""
    fixed = {(r["robot"], r["seed"]): r for r in rows["fixed"]}
    out = {}
    for name, rs in rows.items():
        both = [(r, fixed[(r["robot"], r["seed"])]) for r in rs
                if r["accepted"] and fixed[(r["robot"], r["seed"])]["accepted"]]
        reduction = (1 - np.mean([a["moves"] for a, _ in both]) / np.mean([b["moves"] for _, b in both])
                     if both else None)
        out[name] = dict(summarise(rs), paired_successes=len(both),
                         move_reduction_vs_fixed=None if reduction is None else float(reduction))
    return out


def decide(stats):
    learned, fixed = stats["learned"], stats["fixed"]
    checks = {
        "acceptance_not_below_fixed": learned["acceptance_rate"] - fixed["acceptance_rate"]
        >= PROMOTION["min_acceptance_vs_fixed"],
        "fewer_moves_on_paired_successes": (learned["move_reduction_vs_fixed"] or 0)
        >= PROMOTION["min_move_reduction"],
        "zero_oracle_false_passes": learned["oracle_false_passes"] <= PROMOTION["max_oracle_false_passes"],
    }
    return checks, all(checks.values())


def run(out_root: Path, iterations=20, eval_episodes=40, menagerie=False, log=print):
    started = time.time()
    run_id = f"probe-learning-{time.time_ns()}"
    policy, history = train(iterations=iterations, log=log)
    robots = [(f"chain{HELDOUT_FAMILY}-{k}", CalibrationEnv(chain_rig(HELDOUT_FAMILY, 9000 + k)))
              for k in range(3)]
    if menagerie:
        for name in ("tidybot", "panda", "ur5e"):
            try:
                robots.append((name, CalibrationEnv(menagerie_rig(name))))
            except Exception as exc:  # Missing assets: report, do not fake.
                log(json.dumps(dict(event="robot_skipped", robot=name, error=str(exc)[:200])))
    policies = [policy, FixedPolicy(), FixedEarlyPolicy(), InformationGainPolicy(), JointRandomPolicy(7)]
    rows = evaluate(policies, robots, eval_episodes, log=log)
    stats = compare(rows)
    per_robot = {name: {p: compare({k: [r for r in v if r["robot"] == name] for k, v in rows.items()})[p]
                        for p in rows} for name, _ in robots}
    checks, promoted = decide(stats)
    result = dict(run_id=run_id, simulation_only=True, backend="MuJoCo kinematic calibration",
                  algorithm="cross-entropy method policy search (episodic RL)",
                  train_robots=[f"chain{d}" for d in TRAIN_FAMILIES],
                  eval_robots=[n for n, _ in robots], policy=policy.to_dict(), promotion_rule=PROMOTION,
                  checks=checks, promoted=promoted, overall=stats, per_robot=per_robot,
                  wall_seconds=time.time() - started,
                  note="Learned experiment selection only. The geometric fit and the held-out 3 mm check "
                       "decide acceptance. Not universal calibration, clinical validation or RGB vision.")
    folder = Path(out_root) / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    (folder / "training.json").write_text(json.dumps(history, indent=2))
    # Alloy Storage accepts .mcap plus .json/.yaml sidecars, so episodes are one JSON array.
    (folder / "episodes.json").write_text(json.dumps(
        [dict(policy=name, **r) for name, rs in rows.items() for r in rs]))
    from .export import export_alloy
    export_alloy(folder, result, history, rows)
    return folder, result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=40)
    parser.add_argument("--menagerie", action="store_true", help="also evaluate on TidyBot, Panda, UR5e")
    parser.add_argument("--out", type=Path, default=Path("recordings/learning"))
    parser.add_argument("--upload", action="store_true", help="upload to Alloy (ALLOY_API_KEY, ALLOY_DATA_URL)")
    args = parser.parse_args(argv)
    folder, result = run(args.out, args.iterations, args.eval_episodes, args.menagerie)
    print(f"\n{'policy':18} {'accepted':>9} {'moves/success':>14} {'vs fixed':>9} {'oracle FP':>9}")
    for name, s in result["overall"].items():
        red = s["move_reduction_vs_fixed"]
        print(f"{name:18} {s['acceptance_rate']:>9.0%} {s['mean_moves_success'] or 0:>14.1f} "
              f"{'' if red is None else f'{-red:+.0%}':>9} {s['oracle_false_passes']:>9}")
    print(f"promoted={result['promoted']} {result['checks']}\n{folder}")
    if args.upload:
        from framesafe.alloy_upload import upload_run
        up = upload_run(folder)
        print(f"Alloy Storage: {up['prefix']} ({len(up['keys'])} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
