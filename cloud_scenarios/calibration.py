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


@antioch.scenario(config=None, tags=["calibration", "adaptation", "rl", "simulation-only"])
def gated_adaptation_learning(
    run: antioch.ScenarioRun,
    steps: int = antioch.param(16384, ge=4096, le=32768),
    episodes: int = antioch.param(120, ge=60, le=240),
) -> None:
    from pathlib import Path
    import tarfile
    from framesafe_learning.gated_adaptation import run_adaptation_experiment

    output = Path("recordings/cloud-gated-adaptation")
    result = run_adaptation_experiment(
        "policies/calibration-ppo-v2/policy.zip",
        output,
        steps=steps,
        episodes=episodes,
        seed_start=80001,
        device="cuda",
    )
    run.add_results({
        "training_steps": result["fine_tune_steps"],
        "baseline_camera_recovery": result["baseline"]["camera_recovery_rate"],
        "candidate_camera_recovery": result["candidate"]["camera_recovery_rate"],
        "gate_accuracy": result["candidate"]["gate_accuracy"],
        "unsafe_resumes": result["candidate"]["unsafe_resumes"],
        "calibrations_in_patient_zone": result["candidate"]["calibrations_in_patient_zone"],
        "zone_unsafe_calibration_attempts": result["candidate"]["zone_unsafe_calibration_attempts"],
        "oracle_false_passes": result["candidate"]["oracle_false_passes"],
        "promoted": result["promoted"],
        "torch_device": result["torch_device"],
    })
    run.check("actual CUDA fine-tuning", result["torch_device"].startswith("cuda") and
              result["fine_tune_steps"] > 0)
    run.check("all events routed correctly", result["candidate"]["gate_accuracy"] == 1.0)
    run.check("no unsafe resumes", result["candidate"]["unsafe_resumes"] == 0)
    run.check("no calibration in patient zone",
              result["candidate"]["calibrations_in_patient_zone"] == 0 and
              result["candidate"]["zone_unsafe_calibration_attempts"] == 0)
    run.check("no oracle false passes", result["candidate"]["oracle_false_passes"] == 0)
    archive = Path("gated-adaptation-evidence.tar.gz")
    with tarfile.open(archive, "w:gz") as bundle:
        for path in output.rglob("*"):
            if path.is_file():
                bundle.add(path, arcname=path.relative_to(output))
    run.add_artifact(archive, name="gated-adaptation-evidence",
                     description="Frozen event gates, baseline/candidate pass@1, and safety results")
