"""Medical adapter regression checks without creating a rendering context."""
import unittest

from sims.framesafe_medical import configure, MedicalApp


class MedicalTests(unittest.TestCase):
    def test_nominal_and_fault_gate(self):
        configure()
        for fault, expected in (("none", "RUN"), ("occlusion", "HOLD"),
                                ("stale", "HOLD"), ("camera_bump", "RUN"),
                                ("camera_bump_hidden", "PAUSED"),
                                ("ref_displaced", "PAUSED"), ("unit_mismatch", "BLOCKED")):
            with self.subTest(fault=fault):
                app = MedicalApp(640, 480, 30)
                app.inject(fault)
                for step in range(240):
                    frame = app.world.frame(step/60)
                    result = app.gate.step(frame)
                    if expected != "RUN":
                        self.assertIsNone(result["cmd"])
                    if fault == "none" and step > 10:
                        self.assertEqual(result["state"], "RUN")
                self.assertEqual(result["state"], expected)
                if fault == "occlusion":
                    self.assertLess(app.world.measurements["needle"]["visible"], 3)
                if fault == "camera_bump":
                    self.assertGreater(app.gate.reloc, 0)
