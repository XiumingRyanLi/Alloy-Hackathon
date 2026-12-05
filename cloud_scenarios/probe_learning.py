"""FrameSafe probe learning on Antioch: train, benchmark on unseen robots, save Alloy-ready evidence.

uv run antioch scenario run framesafe_probe_learning --no-stream
Simulation only (MuJoCo kinematics inside the Antioch engine container).
"""

import antioch


@antioch.scenario(tags=["calibration", "rl", "simulation-only"], capture=False,
                  config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def framesafe_probe_learning(run: antioch.ScenarioRun, iterations: int = 25, eval_episodes: int = 40) -> None:
    import json
    from pathlib import Path
    import tarfile

    from framesafe_learn.train import run as train_and_benchmark

    def log(line):
        run.raise_if_cancelled()
        print(line, flush=True)

    folder, result = train_and_benchmark(Path("/tmp/framesafe-learning"), iterations, eval_episodes,
                                         menagerie=False, log=log)
    learned, fixed = result["overall"]["learned"], result["overall"]["fixed"]
    run.add_results({
        "promoted": result["promoted"],
        "learned_acceptance_rate": learned["acceptance_rate"],
        "fixed_acceptance_rate": fixed["acceptance_rate"],
        "information_gain_acceptance_rate": result["overall"]["information_gain"]["acceptance_rate"],
        "learned_moves_per_success": learned["mean_moves_success"],
        "fixed_moves_per_success": fixed["mean_moves_success"],
        "move_reduction_vs_fixed": learned["move_reduction_vs_fixed"],
        "oracle_false_passes": learned["oracle_false_passes"],
        "eval_robots": ",".join(result["eval_robots"]),
        "wall_seconds": result["wall_seconds"],
    })
    run.check("no oracle false passes", learned["oracle_false_passes"] == 0)
    run.check("acceptance not below fixed sweep", result["checks"]["acceptance_not_below_fixed"])
    run.check("at least 15% fewer moves", result["checks"]["fewer_moves_on_paired_successes"])
    archive = Path("/tmp/framesafe-learning") / "alloy-run.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(folder, arcname=folder.name)
    run.add_artifact(archive, name="alloy-run.tar.gz",
                     description="Alloy Storage folder: MCAP, metadata, policy, per-episode results")
    print(json.dumps({k: result[k] for k in ("run_id", "promoted", "checks")}))
