"""Run offline with no model weights or network."""

import unittest
from pathlib import Path

import numpy as np
import zarr

from depth import GROUPS, anchors, precision_metrics, sample, spatial_sum
from prepare import SURFACES, windows


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.native = np.broadcast_to(
            np.arange(65, dtype=np.uint8)[:, None, None], (65, 9, 10)
        )
        self.sums = spatial_sum(self.native)

    def test_center_and_spacing(self):
        self.assertEqual(self.sums.shape, (65, 2, 2))
        for d, v in enumerate(GROUPS["mixed"], 2):
            p = sample(self.sums, v)
            np.testing.assert_array_equal(p[:, 0, 0], 32 + d * np.arange(-8, 9))

    def test_reject_cropped_overview(self):
        with self.assertRaises(ValueError):
            spatial_sum(self.native[:17])
        with self.assertRaises(ValueError):
            sample(self.sums[:17], "step4")

    def test_box_bounds_and_ties(self):
        # Independent reference: average native 4 x 4 x 4 cubes, rounded once.
        r = np.random.default_rng(99).integers(0, 256, size=(65, 8, 8), dtype=np.uint8)
        b = sample(spatial_sum(r), "box")
        for i in [0, 1, 8, 16]:
            ids = np.clip(np.arange(i * 4 - 1, i * 4 + 3), 0, 64)
            self.assertEqual(b[i, 1, 0], round(float(r[ids, 4:8, 0:4].mean())))
        maximum = np.full_like(self.sums, 16 * 255)
        for v in ("smooth", "box_plus", "box_minus", "step2"):
            self.assertTrue((sample(maximum, v) == 255).all())

    def test_average_precision_groups_ties(self):
        np.testing.assert_allclose(
            precision_metrics([1, 0, 1], [0.5, 0.5, 0.75])[0], 5 / 6
        )
        self.assertAlmostEqual(precision_metrics([1, 0], [0.2, 0.2])[0], 0.5)
        self.assertTrue(np.isnan(precision_metrics([0], [0.6])[0]))
        self.assertEqual(precision_metrics([0, 1], [0, 1]), (1, 1, 1))

    def test_selection_uses_only_validity(self):
        a = np.ones((1024, 1024), bool)
        self.assertEqual(windows(a), [(64, 64), (64, 448), (448, 64), (448, 448)])
        self.assertEqual(len(anchors((384, 384))), 25)
        self.assertEqual(anchors((128, 128)), [(0, 0)])
        a[:] = False
        a[100, 100] = True
        self.assertEqual(len(anchors(a.shape, a)), 4)

    def test_supplied_examples(self):
        for key in SURFACES:
            path = Path(__file__).parent / "samples" / f"{key}.zarr.zip"
            with self.subTest(key=key), zarr.storage.ZipStore(path, mode="r") as f:
                g = zarr.open_group(store=f, mode="r")
                s = g["xy_sum"][:]
                self.assertEqual(s.shape, (65, 384, 384))
                self.assertLessEqual(int(s.max()), 4080)
                delta = np.abs(g["overview"][:] - s[:17].astype(np.float32) / 16)
                self.assertLess(float(delta.mean()), 0.5)
                valid = g["validation_mask"][:] != 0
                self.assertEqual(int(valid.sum()), 256**2)
                self.assertTrue(valid[32, 64:320, 64:320].all())
                np.testing.assert_array_equal(
                    g["inklabels"][:][valid], (g["ink_count"][:] >= 8).ravel()
                )
