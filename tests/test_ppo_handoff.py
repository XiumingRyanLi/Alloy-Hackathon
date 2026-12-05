"""The handoff must include reproducible, integrity-checked policy artifacts."""

import csv
import hashlib
import json
from pathlib import Path
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]


class PpoHandoffTests(unittest.TestCase):
    def test_checkpoint_integrity_and_provenance(self):
        folder = ROOT / "policies/calibration-ppo-v2"
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertTrue(manifest["simulation_only"])
        self.assertTrue(manifest["experimental_not_promoted"])
        self.assertEqual(manifest["steps"], 131072)
        for name, record in manifest["checkpoints"].items():
            data = (folder / name).read_bytes()
            self.assertEqual(len(data), record["bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), record["sha256"])
            with zipfile.ZipFile(folder / name) as checkpoint:
                self.assertEqual(checkpoint.read("_stable_baselines3_version").decode(), "2.9.2")

    def test_published_results_match_all_episode_rows(self):
        with (ROOT / "experiments/calibration-crossrobot-episodes.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 640)
        expected = {"fixed": 97, "information_gain": 95, "learned": 94, "untrained": 0}
        for strategy, accepted in expected.items():
            selected = [row for row in rows if row["strategy"] == strategy]
            self.assertEqual(len(selected), 160)
            self.assertEqual(sum(row["accepted"] == "True" for row in selected), accepted)
            self.assertEqual(sum(row["fault_for_scoring_only"] in ("normal", "occluder")
                                 for row in selected), 112)
            self.assertTrue(all(row["oracle_false_pass"] == "False" for row in selected))
            self.assertTrue(all(30001 <= int(row["seed"]) <= 30040 for row in selected))
