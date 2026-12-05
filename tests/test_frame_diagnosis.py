"""Unknown-axis recovery, including reflections, without injection metadata."""

from itertools import permutations, product
import unittest
import numpy as np

from sims.frame_diagnosis import fit_mapping, diagnose


class DiagnosisTests(unittest.TestCase):
    def test_all_48_axis_conventions_on_both_channels(self):
        rng = np.random.default_rng(27)
        known = rng.normal(0,.12,(40,3))+(.6,.1,.8)
        a = np.deg2rad(12)
        rotation = np.array(((np.cos(a),-np.sin(a),0),(np.sin(a),np.cos(a),0),(0,0,1)))
        position = np.array((1.4,-1.,1.6))
        canonical = (known-position)@rotation
        for channel in ("camera","probe"):
            for order in permutations(range(3)):
                for signs in product((-1.,1.),repeat=3):
                    with self.subTest(channel=channel,order=order,signs=signs):
                        axes = np.eye(3)[list(order)]*np.array(signs)[:,None]
                        tool = fit_mapping(canonical@axes.T,known)
                        reference = fit_mapping(canonical@axes.T if channel=="camera" else canonical,known)
                        result = diagnose(tool,reference,np.eye(3),position,np.eye(3),np.eye(3),1.)
                        np.testing.assert_allclose(result[channel+"_axes"],axes.T,atol=1e-10)
                        np.testing.assert_allclose(tool.apply(canonical@axes.T),known,atol=1e-12)
                        self.assertAlmostEqual(result["camera_rotation_deg"],12.,places=8)

    def test_unseen_points_with_units_and_composed_channel_flips(self):
        rng = np.random.default_rng(4)
        known = rng.normal(0,.2,(40,3))
        position = np.array((.8,-.7,1.4))
        camera = np.diag((-1.,1.,1.))
        probe = np.eye(3)[[2,1,0]]
        raw = ((known-position)@camera.T@probe.T)*1000
        raw += rng.normal(0,.2,raw.shape)
        fit = fit_mapping(raw[:30],known[:30])
        reference = fit_mapping((known-position)@camera.T*1000,known)
        report = diagnose(fit,reference,np.eye(3),position,np.eye(3),np.eye(3),1.)
        self.assertIn("Camera output axes changed",report["title"])
        self.assertIn("Probe output axes changed",report["title"])
        self.assertIn("units",report["title"])
        self.assertLess(np.max(np.linalg.norm(fit.apply(raw[30:])-known[30:],axis=1)),.001)

    def test_degenerate_data_rejected(self):
        line = np.column_stack((np.arange(10),np.zeros((10,2))))
        with self.assertRaises(ValueError):
            fit_mapping(line,line)
