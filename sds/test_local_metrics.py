import unittest
from types import SimpleNamespace
import numpy as np
from local_metrics import LocalMetrics


class LocalTest(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.arange(-7, 8), np.arange(-7, 8))
        xy = np.column_stack((x.ravel(), y.ravel()))
        faces = []
        for i in range(len(xy)):
            if max(xy[i]) < 7:
                faces.extend([[i, i+1, i+16], [i, i+16, i+15]])
        n = len(xy)
        self.v = n//2
        self.scene = SimpleNamespace(V=xy, h0=np.ones(n), F=np.array(faces),
                                     M=np.ones(n), R=10, is_fixed=np.zeros(n, bool))

    def check(self, h, valid=None):
        s = self.scene
        if valid is None:
            valid = ~s.is_fixed
        metric = LocalMetrics(s, s.h0, valid, [self.v])
        return metric.details(h)[0]

    def test_translation_and_tilt(self):
        s = self.scene
        flat = self.check(s.h0 + 2)
        self.assertAlmostEqual(flat["normal_deg"], 0)
        self.assertAlmostEqual(flat["relief_delta_px"], 0)
        tilt = self.check(s.h0 + 10 + s.V[:, 0])
        self.assertAlmostEqual(tilt["normal_deg"], 45)
        self.assertAlmostEqual(tilt["relief_delta_px"], 0)

    def test_pit_on_either_sheet(self):
        for sign in (1, -1):
            self.scene.h0.fill(sign)
            h = self.scene.h0.copy()
            h[self.v] *= .8
            result = self.check(h)
            self.assertAlmostEqual(result["relief_delta_px"], -2)
            self.assertGreater(result["normal_deg"], 0)

    def test_invalid_reference(self):
        s = self.scene
        valid = s.V[:, 0] >= 0
        row = self.check(s.h0, valid)
        self.assertTrue(np.isnan(row["relief_px"]))
        self.assertAlmostEqual(row["normal_deg"], 0)
        valid[self.v] = False
        result = LocalMetrics.summarize([self.check(s.h0, valid)])
        self.assertEqual((result["normal_n"], result["relief_n"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
