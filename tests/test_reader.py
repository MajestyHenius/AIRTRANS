"""In-memory checks of the public interfaces. No recordings required."""

import unittest

import numpy as np

from airtrans.evaluate import counts, pooled
from airtrans.records import aligned


class Models(unittest.TestCase):
    def test_frozen_checkpoints(self):
        from airtrans import graco, ntu
        for name in ("eee_03", "rtp_02", "sbs_02"):
            self.assertFalse(ntu.load_model(name).training)
        self.assertFalse(graco.load_model().training)


class Records(unittest.TestCase):
    def setUp(self):
        self.scan = dict(point_id=np.arange(4), frame=np.array(8))

    def test_permuted_records(self):
        p = dict(point_id=np.array([2, 3, 1, 0]), pred=np.array([0, 0, 1, -1]))
        np.testing.assert_array_equal(aligned(self.scan, p, "pred"), [-1, 1, 0, 0])

    def test_partial_reference(self):
        r = dict(point_id=np.array([2]), label=np.array([1]))
        np.testing.assert_array_equal(aligned(self.scan, r, "label"), [-1, -1, 1, -1])

    def test_bad_ids(self):
        for ids in ([0, 2], [0, 1, 1, 3], [1, 2, 3, 4]):
            pred = dict(point_id=np.array(ids), pred=np.zeros(len(ids)))
            with self.assertRaises(ValueError):
                aligned(self.scan, pred, "pred")

    def test_wrong_frame(self):
        r = dict(point_id=np.arange(4), label=np.ones(4), frame=np.array(9))
        with self.assertRaises(ValueError):
            aligned(self.scan, r, "label")


class Metrics(unittest.TestCase):
    def test_abstentions(self):
        ref = np.array([[0, 0, 1, 1, -1]])
        row = counts(np.array([[0, -1, -1, 1, 0]]), ref)
        self.assertEqual((row["U0"], row["U1"]), (1, 1))
        summary = pooled([row])
        self.assertEqual(summary["coverage"], 0.5)
        self.assertEqual(summary["Recall"], 50)
        self.assertIsNone(summary["MCC"])
        self.assertIsNone(summary["BF1"])

    def test_pooled_counts(self):
        a = counts(np.zeros((1, 1), int), np.ones((1, 1), int))
        b = counts(np.ones((1, 3), int), np.ones((1, 3), int))
        self.assertEqual(pooled([a, b])["Recall"], 75)

    def test_boundary(self):
        ref = np.zeros((16, 64), int)
        ref[:, 30:] = 1
        clean = counts(ref, ref)
        self.assertEqual(pooled([clean])["BF1"], 100)
        extra = counts(ref, np.zeros_like(ref))
        self.assertAlmostEqual(pooled([clean, extra])["BF1"], 200 / 3)
        self.assertIsNone(pooled([extra])["BF1"])

    def test_empty_region(self):
        blank = np.full((16, 64), -1)
        with self.assertRaises(ValueError):
            pooled([counts(blank, blank)])


if __name__ == "__main__":
    unittest.main()
