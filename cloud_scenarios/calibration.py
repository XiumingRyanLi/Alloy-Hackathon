"""A bounded CUDA policy experiment, published as a real Antioch scenario."""

import antioch


@antioch.scenario(config=None, tags=["calibration", "rl", "simulation-only"])
def calibration_probe_learning(
    run: antioch.ScenarioRun,
    steps: int = antioch.param(32768, ge=1024, le=131072),
    max_seconds: int = antioch.param(600, ge=30, le=900),
) -> None:
    from pathlib import Path
    import tarfile
    from framesafe_learning.train import run_training

    output = Path("recordings/cloud-calibration")
    contract = "experiments/calibration-v2.json" if steps == 131072 else "experiments/calibration-v1.json"
    result = run_training(output, steps=steps, max_seconds=max_seconds, device="cuda", contract_path=contract)
    run.add_results({"training_steps": result["actual_steps"],
                     "baseline_recovery_rate": result["baseline_metrics"]["recovery_rate"],
                     "learned_recovery_rate": result["candidate_metrics"]["recovery_rate"],
                     "heuristic_recovery_rate": result["information_gain_metrics"]["recovery_rate"],
                     "oracle_false_passes": result["candidate_metrics"]["oracle_false_passes"],
                     "promoted": result["promoted"], "torch_device": result["torch_device"]})
    run.check("actual CUDA training", result["torch_device"].startswith("cuda") and result["actual_steps"] > 0)
    run.check("no oracle false passes", result["candidate_metrics"]["oracle_false_passes"] == 0)
    # A rejected candidate remains a valid completed experiment, not a fabricated win.
    archive = Path("calibration-evidence.tar.gz")
    with tarfile.open(archive, "w:gz") as bundle:
        for path in output.iterdir():
            bundle.add(path, arcname=path.name)
    run.add_artifact(archive, name="calibration-evidence", description="Policy, baseline, held-out comparisons and frozen protocol")
