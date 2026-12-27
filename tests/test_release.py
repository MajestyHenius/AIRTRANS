"""Small offline tests. Run from the repository root with unittest discover."""

import unittest
import warnings

import numpy as np
import torch

from airtrans import graco, ntu, sbs02, verify


class Evidence(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(verify.check_scores(), 63)
        self.assertEqual(verify.check_runtime(), 720)

    def test_replay(self):
        scores = dict(sbs02.replay())
        self.assertEqual(scores["Geometry only"]["FP"], 9)
        self.assertEqual(scores["AIRTRANS"]["FP"], 7)
        self.assertEqual(scores["AIRTRANS"]["FN"], 15)
        self.assertAlmostEqual(scores["AIRTRANS"]["F1"], 92.36111111)

    def test_abstentions(self):
        row = dict(TN=9, FP=1, FN=1, TP=3, U0=4, U1=2,
                   refBC=1, predBC=1, hitPred=1, hitRef=1)
        scores = verify.pooled([row])
        self.assertAlmostEqual(scores["coverage"], .7)
        self.assertAlmostEqual(scores["Recall"], 50)
        self.assertAlmostEqual(scores["Precision"], 75)
        self.assertIsNone(scores["MCC"])
        self.assertIsNone(scores["BF1"])

    def test_empty_contours(self):
        row = dict(TN=3, FP=0, FN=1, TP=0, U0=0, U1=0,
                   refBC=0, predBC=0, hitPred=0, hitRef=0)
        scores = verify.pooled([row])
        self.assertEqual(scores["MCC"], 0)
        self.assertIsNone(scores["BF1"])


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_load_weights(self):
        for name in ("eee_03", "sbs_02", "rtp_02"):
            self.assertFalse(ntu.load_model(name).training)
        self.assertFalse(graco.load_model().training)

    def test_ntu_empty(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pred = ntu.predict_range(np.zeros((16, 1024)), "eee_03", 0)
        self.assertTrue((pred == -1).all())

    def test_ntu_plane(self):
        phase = 2 * np.pi * (np.arange(1024) - 266) / 1024
        r = np.broadcast_to(4 / np.maximum(0.2, np.cos(phase)), (16, 1024)).copy()
        r[:, np.cos(phase) < 0.3] = 0
        est = ntu.predict_range(r, "eee_03", 1562)
        self.assertEqual(est.shape, r.shape)
        self.assertTrue((est[:, 266] >= 0).all())
        self.assertTrue((est[r == 0] == -1).all())

    def test_graco_ids(self):
        # Two incomplete firing cycles, including zero-range records.
        raw = dict(xyz=np.zeros((6, 3)), ring=np.array([0, 1, 14, 0, 3, 11]),
                   time=np.arange(6.0), point_id=np.array([9, 1, 3, 2, 12, 4]))
        grid = graco.organize(raw)
        result, fit = graco.predict(grid, 0.5)
        self.assertEqual(fit["status"], "unavailable")
        np.testing.assert_array_equal(result["point_id"], raw["point_id"])
        self.assertTrue((result["pred"] == -1).all())
        with self.assertRaises(ValueError):
            graco.organize(dict(raw, point_id=np.zeros(6, dtype=int)))


if __name__ == "__main__":
    unittest.main()
