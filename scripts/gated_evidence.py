"""Export gated-adaptation evidence to Alloy JSON/MCAP storage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from alloy_connect import connection_settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--antioch-run", required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    result = json.loads(args.result.read_text())
    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    run_id = result["run_id"]
    folder = args.result.parent/"alloy-export"/run_id
    folder.mkdir(parents=True, exist_ok=True)
    export = {
        **result,
        "antioch_scenario_run_id": args.antioch_run,
        "baseline_evaluation": baseline,
        "candidate_evaluation": candidate,
    }
    (folder/"result.json").write_text(json.dumps(export, indent=2, allow_nan=False))
    (folder/"metadata.json").write_text(json.dumps({
        "run_id": run_id,
        "task": "event_gated_active_calibration",
        "simulation_only": True,
        "policy_promoted": result["promoted"],
        "antioch_scenario_run_id": args.antioch_run,
        "source_result_sha256": hashlib.sha256(args.result.read_bytes()).hexdigest(),
        "timestamp_basis": "MCAP export wall clock, not sensor acquisition time",
    }, indent=2))

    from mcap.writer import Writer
    with (folder/"episodes.mcap").open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        schema = writer.register_schema("GatedCalibrationEpisode", "jsonschema",
                                        json.dumps({"type": "object"}).encode())
        for label, evaluation in (("baseline", baseline), ("candidate", candidate)):
            channel = writer.register_channel("framesafe/gated_adaptation/"+label,
                                              "json", schema)
            for row in evaluation["rows"]:
                exported_at = time.time_ns()
                writer.add_message(channel, exported_at,
                                   json.dumps(row, allow_nan=False).encode(), exported_at)
        writer.finish()

    if not args.upload:
        print(json.dumps({"exported": str(folder), "uploaded": False}))
        return

    from alloy import storage
    endpoint, key = connection_settings()
    prefix = "framesafe/runs/"+run_id
    try:
        with storage.connect(base_url=endpoint, api_key=key, timeout=30) as client:
            uploaded = client.upload_folder(folder, path=prefix, overwrite=False)
            listing = client.list_files(path=prefix, max_keys=100)
        receipt = {
            "prefix": uploaded.prefix,
            "files_uploaded": len(uploaded.files),
            "files_verified": len(listing.files),
            "run_id": run_id,
            "antioch_scenario_run_id": args.antioch_run,
        }
    except Exception as exc:
        print(json.dumps({"uploaded": False, "error_type": type(exc).__name__,
                          "http_status": getattr(exc, "status_code", None)}))
        raise SystemExit(1)
    receipt_path = args.result.parent/f"alloy-receipt-{run_id}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
