"""Medical adapter regression checks without creating a rendering context."""
import unittest
import numpy as np

from sims.framesafe_medical import configure, MedicalApp


class MedicalTests(unittest.TestCase):
    def test_probe_then_translate_and_reprobe(self):
        configure()
        app = MedicalApp(640, 480, 30)
        session = app.session
        self.assertFalse(session.approved)
        session.action("probe")
        previous = app.d.qpos.copy()
        velocity = np.zeros_like(previous)
        for _ in range(6000):
            session.step(1/60)
            current_velocity = (app.d.qpos-previous)*60
            self.assertLessEqual(float(np.max(np.abs(current_velocity))),np.radians(8)+1e-5)
            self.assertLessEqual(float(np.max(np.abs(current_velocity-velocity)))*60,np.radians(15)+1e-3)
            previous, velocity = app.d.qpos.copy(), current_velocity
            if not session.probing:
                break
        self.assertTrue(session.approved, session.message)
        self.assertEqual(len(session.samples), 14)
        self.assertGreater(session.before_mm, 30)
        self.assertLess(session.after_mm, 3)
        calibration = session.estimate.copy()
        orientation = app.world.cam_true[:3,:3].copy()
        position = app.world.cam_true[:3,3].copy()
        joints = app.d.qpos.copy()
        session.action("tracker_left")
        for _ in range(100):
            session.step(1/60)
        self.assertFalse(session.approved)
        np.testing.assert_allclose(session.original,calibration)
        np.testing.assert_allclose(app.world.cam_true[:3,3],position+[-.05,0,0])
        np.testing.assert_allclose(app.world.cam_true[:3,:3],orientation)
        np.testing.assert_allclose(app.m.geom_pos[session.stand_ids],session.stand_home+[-.05,0,0])
        np.testing.assert_allclose(app.d.qpos,joints)
        np.testing.assert_allclose(session.estimate,calibration)
        session.action("probe")
        for _ in range(6000):
            session.step(1/60)
            if not session.probing:
                break
        self.assertTrue(session.approved, session.message)
        self.assertGreater(session.before_mm, 40)
        self.assertLess(session.after_mm,3)
        self.assertIn("Camera moved",session.diagnosis["title"])

    def test_channel_flip_detected_without_injection_label_and_recovered(self):
        configure()
        app = MedicalApp(640,480,30)
        session = app.session
        def probe():
            session.action("probe")
            for _ in range(2400):
                session.step(1/30)
                if not session.probing:
                    break
            self.assertTrue(session.approved,session.message)
        probe()
        # Change the sensor channel directly: the detector gets no fault action or label.
        app.world.probe_axes = np.diag((1.,-1.,1.))
        for _ in range(4):
            session.step(1/60)
        self.assertFalse(session.approved)
        self.assertFalse(session.diagnosis["confirmed"])
        self.assertGreater(session.monitor_error_mm,3)
        probe()
        self.assertIn("Probe output axes changed",session.diagnosis["title"])
        self.assertNotIn("Camera output axes changed",session.diagnosis["title"])
        self.assertLess(session.after_mm,3)
        self.assertTrue(session.diagnosis["confirmed"])
        session.action("camera_flip_z")
        session.action("camera_swap_xy")
        session.action("unit_mismatch")
        for _ in range(4):
            session.step(1/60)
        probe()
        self.assertIn("Camera output axes changed",session.diagnosis["title"])
        self.assertIn("units",session.diagnosis["title"])
        self.assertLess(session.after_mm,3)

    def test_stale_and_missing_tracking_cannot_be_probed_away(self):
        configure()
        app = MedicalApp(640,480,30)
        for action in ("stale","occlusion"):
            app.session.reset()
            app.session.action(action)
            app.session.step(1/60)
            app.session.action("probe")
            self.assertFalse(app.session.probing)
            self.assertFalse(app.session.approved)

    def test_view_controls_do_not_move_tracker(self):
        configure()
        app = MedicalApp(640,480,30)
        camera = app.world.cam_true.copy()
        azimuth = app.cam.azimuth
        app.session.view(dict(kind="orbit",x=50,y=10))
        self.assertNotEqual(app.cam.azimuth,azimuth)
        app.session.view(dict(kind="pan",x=20,y=20))
        distance = app.cam.distance
        app.session.view(dict(kind="zoom",y=-100))
        self.assertLess(app.cam.distance,distance)
        np.testing.assert_allclose(app.world.cam_true,camera)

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
