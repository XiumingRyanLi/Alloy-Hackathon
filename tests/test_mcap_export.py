"""Run record → MCAP + metadata sidecar folder for Alloy Storage."""

import json
import tempfile
import unittest
from pathlib import Path

from mcap.reader import make_reader

from framesafe.contract import load_contract
from framesafe.evidence import RunRecorder
from framesafe.gate import evaluate_calibration, evaluate_tick
from framesafe.mcap_export import export_run
from framesafe.state import State
from tests.test_gate import calibration, tick

CONTRACT = load_contract()


def run_record():
    rec = RunRecorder(CONTRACT, "tidybot_corner")
    cal = calibration()
    rec.set_calibration(cal, evaluate_calibration(CONTRACT, cal))
    for i in range(3):
        t = tick(now=1.0 + i * 0.03)
        v = evaluate_tick(CONTRACT, cal, t, None)
        rec.observe(t.now_s, State.ACTIVE, v, commanded=True)
        rec.sample(t, State.ACTIVE, v)
    rec.mark_fault(1.1, "camera")
    return rec.finish()


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = export_run(run_record(), Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_folder_contents(self):
        names = sorted(p.name for p in self.folder.iterdir())
        self.assertEqual(names, ["framesafe_run.mcap", "metadata.json", "run_record.json"])

    def test_metadata_is_flat(self):
        meta = json.loads((self.folder / "metadata.json").read_text())
        self.assertEqual(meta["setup"], "tidybot_corner")
        self.assertEqual(meta["injected_fault"], "camera")
        self.assertEqual(meta["contract_version"], CONTRACT.version)
        self.assertEqual(meta["final_state"], "ACTIVE")
        self.assertTrue(all(not isinstance(v, (dict, list)) for v in meta.values()))

    def test_mcap_topics_and_counts(self):
        with open(self.folder / "framesafe_run.mcap", "rb") as f:
            counts, first = {}, {}
            for schema, channel, message in make_reader(f).iter_messages():
                self.assertEqual(channel.message_encoding, "json")
                self.assertEqual(schema.encoding, "jsonschema")
                counts[channel.topic] = counts.get(channel.topic, 0) + 1
                first.setdefault(channel.topic, json.loads(message.data))
        self.assertEqual(counts["/framesafe/gate"], 3)
        self.assertEqual(counts["/framesafe/tracker/tool"], 3)
        self.assertEqual(counts["/framesafe/robot/tool_fk"], 3)
        self.assertEqual(counts["/framesafe/calibration"], 1)
        self.assertGreaterEqual(counts["/framesafe/events"], 2)
        self.assertEqual(first["/framesafe/gate"]["diagnosis"], "ok")
        self.assertIn("tool_agreement_m", first["/framesafe/gate"])
        self.assertIn("position_x", first["/framesafe/tracker/tool"])


if __name__ == "__main__":
    unittest.main()
