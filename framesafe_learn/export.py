"""Write a probe-learning run as an Alloy Storage folder (MCAP + metadata sidecar).

Same layout as framesafe.mcap_export, so framesafe.alloy_upload.upload_run works on it:
    probe_learning.mcap   /framesafe/learn/training, /framesafe/learn/episode, /framesafe/learn/probe
    metadata.json         flat key/values Alloy attaches to the recording
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from mcap.writer import Writer

TOPICS = {
    "/framesafe/learn/training": "framesafe.TrainingIteration",
    "/framesafe/learn/episode": "framesafe.CalibrationEpisode",
    "/framesafe/learn/probe": "framesafe.ProbeDecision",
}


def metadata(result: dict) -> dict:
    learned, fixed = result["overall"]["learned"], result["overall"]["fixed"]
    return {
        "framesafe_schema": "probe-learning-v1", "run_id": result["run_id"], "simulated": True,
        "algorithm": result["algorithm"], "promoted": result["promoted"],
        "train_robots": ",".join(result["train_robots"]), "eval_robots": ",".join(result["eval_robots"]),
        "learned_acceptance_rate": learned["acceptance_rate"], "fixed_acceptance_rate": fixed["acceptance_rate"],
        "learned_moves_per_success": learned["mean_moves_success"],
        "fixed_moves_per_success": fixed["mean_moves_success"],
        "move_reduction_vs_fixed": learned["move_reduction_vs_fixed"],
        "oracle_false_passes": learned["oracle_false_passes"],
    }


def export_alloy(folder: Path, result: dict, history: list, rows: dict) -> Path:
    folder = Path(folder)
    (folder / "metadata.json").write_text(json.dumps(metadata(result), indent=2, allow_nan=False))
    start = time.time_ns()
    with open(folder / "probe_learning.mcap", "wb") as stream:
        writer = Writer(stream)
        writer.start(profile="", library="framesafe")
        channels = {}
        for topic, schema in TOPICS.items():
            sid = writer.register_schema(name=schema, encoding="jsonschema",
                                         data=json.dumps({"title": schema, "type": "object"}).encode())
            channels[topic] = writer.register_channel(topic=topic, message_encoding="json", schema_id=sid)
        seq = 0

        def emit(topic, t_ns, message):
            nonlocal seq
            seq += 1
            writer.add_message(channel_id=channels[topic], log_time=t_ns, publish_time=t_ns, sequence=seq,
                               data=json.dumps(message, allow_nan=False).encode())

        for h in history:  # one simulated second per training iteration
            emit("/framesafe/learn/training", start + h["iteration"] * 10**9, h)
        t = start + (len(history) + 1) * 10**9
        for policy, rs in rows.items():
            for r in rs:
                for k, action in enumerate(r["trace"]):
                    emit("/framesafe/learn/probe", t + k * 10**6,
                         dict(policy=policy, robot=r["robot"], seed=r["seed"], step=k, action=action))
                episode = {k: v for k, v in r.items() if k != "trace"}
                emit("/framesafe/learn/episode", t + 50 * 10**6, dict(policy=policy, **episode))
                t += 10**8
        writer.finish()
    return folder
