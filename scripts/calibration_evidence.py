"""Export synthetic experiment results to MCAP/JSON; upload only when requested."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from alloy_connect import connection_settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--evaluation", type=Path, help="Cross-robot evaluation JSON for this frozen policy")
    parser.add_argument("--untrained-evaluation", type=Path)
    parser.add_argument("--antioch-run", help="Originating actual Antioch scenario run ID")
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    if args.evaluation:
        evaluation = json.loads(args.evaluation.read_text())
        source_policy = result["run_id"]
        seeds = [row["seed"] for row in evaluation["learned"]["rows"]]
        result["run_id"] += f"-crossrobot-{min(seeds)}"
        result["source_policy_run_id"] = source_policy
        result["baseline_metrics"] = evaluation["fixed"]
        result["candidate_metrics"] = evaluation["learned"]
        result["information_gain_metrics"] = evaluation["information_gain"]
        result["eval_robots"] = sorted({row["robot"] for row in evaluation["learned"]["rows"]})
        result.pop("untrained_metrics", None)
        if args.untrained_evaluation:
            result["untrained_metrics"] = json.loads(args.untrained_evaluation.read_text())["learned"]
        baseline = {(r["robot"], r["seed"]): r for r in evaluation["fixed"]["rows"] if r["accepted"]}
        paired = [(baseline[(r["robot"], r["seed"])]["moves"], r["moves"])
                  for r in evaluation["learned"]["rows"]
                  if r["accepted"] and (r["robot"], r["seed"]) in baseline]
        result["matched_success_pairs"] = len(paired)
        result["matched_probe_reduction"] = 1-sum(b for _, b in paired)/sum(a for a, _ in paired) if paired else None
        m = evaluation["learned"]
        result["promoted"] = (m["recovery_rate"] >= max(.8, evaluation["fixed"]["recovery_rate"])
                               and m["oracle_false_passes"] == 0 and m["joint_limit_violations"] == 0
                               and bool(paired) and result["matched_probe_reduction"] >= .15)
        result["decision"] = "accept" if result["promoted"] else "reject"
    if args.antioch_run:
        result["antioch_scenario_run_id"] = args.antioch_run
    run_id = result["run_id"]
    folder = args.result.parent/"alloy-export"/run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (folder/"metadata.json").write_text(json.dumps({"run_id": run_id, "simulation_only": True,
        "task": "active_calibration", "policy_promoted": result["promoted"],
        "result_sha256": hashlib.sha256(args.result.read_bytes()).hexdigest(),
        "backend": result["backend"], "device": result["torch_device"],
        "timestamp_basis": "MCAP export wall clock, not original sensor acquisition time"}, indent=2))
    # JSON is directly supported by Alloy; MCAP gives the per-episode timeline.
    from mcap.writer import Writer
    with (folder/"episodes.mcap").open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        schema = writer.register_schema("CalibrationEpisode", "jsonschema", json.dumps({"type": "object"}).encode())
        for label in ("baseline_metrics", "candidate_metrics", "information_gain_metrics", "untrained_metrics"):
            channel = writer.register_channel("framesafe/calibration/"+label, "json", schema)
            for i, row in enumerate(result.get(label, {}).get("rows", [])):
                exported_at = time.time_ns()
                writer.add_message(channel, exported_at, json.dumps(row, allow_nan=False).encode(), exported_at)
        writer.finish()
    if not args.upload:
        print(json.dumps({"exported": str(folder), "uploaded": False}))
        return
    from alloy import storage
    endpoint, key = connection_settings()
    path = "framesafe/runs/"+run_id
    try:
        with storage.connect(base_url=endpoint, api_key=key, timeout=30) as client:
            uploaded = client.upload_folder(folder, path=path, overwrite=False)
            listing = client.list_files(path=path, max_keys=100)
        receipt = {"prefix": uploaded.prefix, "files_uploaded": len(uploaded.files),
                   "files_verified": len(listing.files), "run_id": run_id}
    except Exception as exc:
        print(json.dumps({"uploaded": False, "error_type": type(exc).__name__,
                          "http_status": getattr(exc, "status_code", None)}))
        raise SystemExit(1)
    (args.result.parent/f"alloy-receipt-{run_id}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
