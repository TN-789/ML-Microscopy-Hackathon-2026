"""Offline tests. Run after reconstruct.py."""

import json
import unittest

import numpy as np

from challenge import DATA, load
from directional import blend_boundary, estimate
from reconstruct import METHODS, RESULTS, holdout, validation_predictions
from score import pack


class ReconstructionTests(unittest.TestCase):
    def test_holdout_geometry(self):
        for _, kind, image in load():
            first = holdout(image, kind)
            second = holdout(image, kind, alternate=True)
            self.assertFalse(np.array_equal(first, second))
            for extra in (first, second):
                self.assertTrue(extra.any())
                self.assertTrue(np.isfinite(image[extra]).all())

    def test_holdout_does_not_leak_into_fit_or_calibration(self):
        for category in ("blobs", "lakes"):
            image = next(a for _, k, a in load() if k == category)
            test = holdout(image, category)
            changed = image.copy()
            changed[test] += 999
            original = validation_predictions(image, category, test)
            poisoned = validation_predictions(changed, category, test)
            for method in METHODS:
                np.testing.assert_array_equal(original[method], poisoned[method])

    def test_constant_surface(self):
        a = np.full((80, 80), 7.0)
        a[30:45, 25:38] = np.nan
        for wide in (True, False):
            mu, sd = estimate(a, wide=wide)
            np.testing.assert_allclose(mu, 7)
            self.assertTrue((sd[np.isnan(a)] > 0).all())
            self.assertLessEqual(sd.max(), 1e-10)
            self.assertTrue((sd[np.isfinite(a)] == 0).all())

    def test_interior_uncertainty_on_textured_surface(self):
        y, x = np.mgrid[:80, :80]
        a = np.sin(x / 5.0) + 0.8 * np.cos(y / 4.0)
        a[30:45, 25:38] = np.nan
        for wide in (True, False):
            _, sd = estimate(a, wide=wide)
            self.assertGreater(sd[37, 31], sd[30, 25])

    def test_payloads_only_contain_gaps(self):
        for method in METHODS:
            payload = pack(method)
            self.assertEqual(len(payload), 42)
            with np.load(DATA / (method + ".npz")) as arrays:
                for key, _, image in load():
                    for suffix in ("__mean", "__std"):
                        name = key + suffix
                        expected = arrays[name][np.isnan(image)].astype(np.float32)
                        np.testing.assert_array_equal(payload[name], expected)

    def test_early_stop_blend(self):
        a = np.array([[1.0, 4.0], [5.0, 2.0], [np.nan, np.nan]])
        mu = np.nan_to_num(a, nan=1.0)
        sd = np.isnan(a).astype(float)
        mean, spread = blend_boundary(a, mu, sd)
        np.testing.assert_allclose(mean[-1], [2.0, 1.25])
        np.testing.assert_allclose(spread[-1] ** 2, [4.0, 1.1875])
        np.testing.assert_array_equal(mean[:-1], a[:-1])
        np.testing.assert_array_equal(spread[:-1], 0.0)

    def test_local_summary_weights_and_calibration(self):
        for suffix in ("", "_alternate"):
            data = json.loads((RESULTS / f"local{suffix}.json").read_text())
            for result in data.values():
                groups = result["by_group"]
                self.assertEqual(len(groups), 6)
                for metric, score in result["overall"].items():
                    self.assertAlmostEqual(score, np.mean([g[metric] for g in groups.values()]))
            for kind, scores in data["directional"]["by_group"].items():
                raw = data["uncalibrated"]["by_group"][kind]
                self.assertEqual(scores["nrmse"], raw["nrmse"])
                if kind in ("lakes", "cutoff"):
                    self.assertEqual(scores, raw)

    def test_official_scores(self):
        reports = {
            method: json.loads((RESULTS / f"{method}_official.json").read_text())
            for method in METHODS
        }
        for report in reports.values():
            groups = report["by_group"]
            self.assertEqual(len(groups), 6)
            self.assertEqual(sum(g["n"] for g in groups.values()), 21)
            for metric in ("nrmse", "crps", "coverage_90", "calib_error"):
                self.assertAlmostEqual(
                    report["overall"][metric], np.mean([g[metric] for g in groups.values()])
                )
        for kind, scores in reports["blend"]["by_group"].items():
            if kind != "cutoff":
                self.assertEqual(scores, reports["directional"]["by_group"][kind])


if __name__ == "__main__":
    unittest.main()
