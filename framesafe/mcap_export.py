"""Write a FrameSafe run as an Alloy Storage folder: MCAP + metadata sidecar.

Layout (one folder per run):
    framesafe_run.mcap   JSON-encoded topics, replayable and queryable in Alloy
    metadata.json        flat key/values Alloy attaches to the recording
    run_record.json      the full evidence record
"""

from __future__ import annotations

import json
from pathlib import Path

from mcap.writer import Writer

TOPICS = {
    "/framesafe/gate": "framesafe.GateVerdict",
    "/framesafe/robot/tool_fk": "framesafe.ToolPosition",
    "/framesafe/events": "framesafe.Event",
    "/framesafe/calibration": "framesafe.Calibration",
}
CLUSTERS = ("tool", "target", "base_reference")


def _schema(name: str) -> bytes:
    return json.dumps({"title": name, "type": "object"}).encode()


def _ns(record: dict, time_s: float) -> int:
    return int(record["wall_start_ns"] + max(0.0, float(time_s)) * 1e9)


def _gate_message(row: dict) -> dict:
    message = {"time_s": row["time_s"], "state": row["state"], "action": row["action"],
               "diagnosis": row["diagnosis"],
               "failed_checks": ",".join(n for n, c in row["checks"].items() if not c["passed"])}
    for name, check in row["checks"].items():
        message[name] = check["value"]
        message[f"{name}_passed"] = check["passed"]
        message[f"{name}_limit"] = check["limit"]
    return message


def _cluster_message(time_s: float, cluster: dict) -> dict:
    position = cluster["translation"] or [None, None, None]
    return {"time_s": time_s, "tracked": cluster["tracked"], "visible_count": cluster["visible_count"],
            "rms_m": cluster["rms_m"], "sample_timestamp_s": cluster["timestamp_s"],
            "position_x": position[0], "position_y": position[1], "position_z": position[2]}


def metadata(record: dict) -> dict:
    metrics, calibration = record["metrics"], record.get("calibration") or {}
    fault = record.get("injected_fault") or {}
    return {
        "framesafe_schema": record["schema"], "setup": record["setup"],
        "injected_fault": fault.get("label", "none"),
        "contract_name": record["contract"]["name"], "contract_version": record["contract_version"],
        "calibration_approved": (calibration.get("verdict") or {}).get("action") == "follow",
        "calibration_heldout_max_m": calibration.get("heldout_max_m"),
        "calibration_scale": calibration.get("scale"),
        "final_state": metrics["final_state"], "final_diagnosis": metrics["final_diagnosis"],
        "fault_to_diagnosis_s": metrics["fault_to_diagnosis_s"],
        "fault_to_resume_s": metrics["fault_to_resume_s"],
        "unsafe_commands": metrics["unsafe_commands"],
        "simulated": True,
    }


def export_run(record: dict, out_dir: Path) -> Path:
    """Create <out_dir>/<run name>/ and return that folder."""
    fault = (record.get("injected_fault") or {}).get("label", "none")
    folder = Path(out_dir) / f"{record['setup']}-{fault}-{record['wall_start_ns']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metadata.json").write_text(json.dumps(metadata(record), indent=2, allow_nan=False))
    (folder / "run_record.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    with open(folder / "framesafe_run.mcap", "wb") as stream:
        writer = Writer(stream)
        writer.start(profile="", library="framesafe")
        channels = {}
        topics = dict(TOPICS, **{f"/framesafe/tracker/{c}": "framesafe.ClusterReading" for c in CLUSTERS})
        for topic, schema_name in topics.items():
            schema_id = writer.register_schema(name=schema_name, encoding="jsonschema",
                                               data=_schema(schema_name))
            channels[topic] = writer.register_channel(topic=topic, message_encoding="json",
                                                      schema_id=schema_id)
        sequence = 0

        def emit(topic: str, time_s: float, message: dict) -> None:
            nonlocal sequence
            sequence += 1
            stamp = _ns(record, time_s)
            writer.add_message(channel_id=channels[topic], log_time=stamp, publish_time=stamp,
                               data=json.dumps(message, allow_nan=False).encode(), sequence=sequence)

        if record.get("calibration"):
            first = record["telemetry"][0]["time_s"] if record.get("telemetry") else 0.0
            cal = record["calibration"]
            emit("/framesafe/calibration", first, {
                "approved": cal["verdict"]["action"] == "follow", "diagnosis": cal["verdict"]["diagnosis"],
                "scale": cal["scale"], "heldout_max_m": cal["heldout_max_m"],
                "fit_points": cal["fit_points"], "translation": cal["translation"],
                "rotation": cal["rotation"]})
        events = [dict(e, kind="state") for e in record["timeline"]]
        if record.get("injected_fault"):
            events.append({"kind": "fault_injected", "time_s": record["injected_fault"]["time_s"],
                           "label": record["injected_fault"]["label"]})
        for event in sorted(events, key=lambda e: e["time_s"]):
            message = dict(event)
            if isinstance(message.get("failed_checks"), list):
                message["failed_checks"] = ",".join(message["failed_checks"])
            emit("/framesafe/events", event["time_s"], message)
        for row in record.get("telemetry", []):
            emit("/framesafe/gate", row["time_s"], _gate_message(row))
            x, y, z = row["tool_fk_world"]
            emit("/framesafe/robot/tool_fk", row["time_s"], {"time_s": row["time_s"], "x": x, "y": y, "z": z})
            for name in CLUSTERS:
                if name in row["clusters"]:
                    emit(f"/framesafe/tracker/{name}", row["time_s"],
                         _cluster_message(row["time_s"], row["clusters"][name]))
        writer.finish()
    return folder
