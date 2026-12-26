"""Offline checks for failure modes in the DSMT methods study."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits
from astropy.wcs import WCS

from download_and_analyze import (CONFIG, manifest, native, obtain, residual, sample_sky,
                                  sky_grid, windows, paired_scores, CLUSTERS)
from dsmt_analysis import (bootstrap_correlation_test, compute_asymmetry,
                           compute_dipole_moment, load_fits_convergence,
                           permutation_correlation)
from make_theory_predictions import audit_row


class MeasurementTests(unittest.TestCase):
    def test_one_sided_interior_injection_cancels_but_edge_survives(self):
        image = np.zeros((64, 64))
        image[28, 42] = 1
        header = {"CDELT1": -0.5/3600, "CDELT2": 0.5/3600}
        self.assertLess(native(image, header, 3)["d_pixel_per_n"], 1e-14)
        image[28, 1] = 1
        row = native(image, header, 3)
        self.assertGreater(row["d_pixel_per_n"], 1e-5)
        self.assertAlmostEqual(row["d_arcsec_cubed"],
                               compute_dipole_moment(residual(image, 3), 0.5)[0])

    def test_zero_support_cannot_masquerade_as_symmetry(self):
        with self.assertRaises(ValueError):
            compute_asymmetry(np.zeros((10, 10)))

    def test_same_size_corruption_cannot_be_analyzed_or_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            row = manifest(yaml.safe_load(CONFIG.read_text()))[3]
            path = Path(folder) / row["filename"]
            path.write_bytes(bytes(row["bytes"]))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                obtain(Path(folder), row, download=True)
            self.assertEqual(path.read_bytes(), bytes(row["bytes"]))

    def test_read_full_header_and_keep_large_finite_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.fits"
            image = np.arange(64, dtype="f4").reshape(8, 8)
            header = fits.Header()
            for number in range(45):
                header.add_history(f"Card {number}")
            fits.writeto(path, image, header)
            actual, _ = load_fits_convergence(path)
            np.testing.assert_array_equal(actual, image)

    def test_wcs_reprojection_and_missing_coverage(self):
        w = WCS(naxis=2)
        w.wcs.crpix = [3.5, 3.5]
        w.wcs.crval = [15, -20]
        w.wcs.cdelt = [-1/3600, 1/3600]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        h = w.to_header()
        image = np.arange(36.0).reshape(6, 6)
        sky = sky_grid(h, dict(side_arcsec=4, step_arcsec=1))
        np.testing.assert_allclose(sample_sky(image, h, sky), image[1:5, 1:5], atol=1e-8)
        with self.assertRaisesRegex(ValueError, "coverage"):
            sample_sky(image, h, sky_grid(h, dict(side_arcsec=8, step_arcsec=1)))

    def test_shifts_move_the_window_and_rotation_center(self):
        image = np.zeros((300, 300))
        image[149:151, 149:151] = 1
        rows = list(windows(image, yaml.safe_load(CONFIG.read_text())["grid"]))
        scores = {(r["dx_arcsec"], r["dy_arcsec"]): r["asymmetry"]
                  for r in rows if r["window_arcsec"] == 150}
        self.assertEqual(scores.pop((0, 0)), 0)
        self.assertEqual(scores, {(3, 0): 1, (-3, 0): 1, (0, 3): 1, (0, -3): 1})

    def test_small_sample_permutations_include_both_tails(self):
        self.assertEqual(permutation_correlation([1, 2], [2, 1])[1], 1)
        self.assertAlmostEqual(permutation_correlation([1, 2, 3], [3, 2, 1])[1], 1/3)
        observed = bootstrap_correlation_test([1600, 2000, 3000], [.037, .044, .030])
        self.assertAlmostEqual(observed["r_observed"], -.5)
        self.assertEqual(observed["p_value"], 1)
        self.assertIsNone(observed["ci_lower"])
        with self.assertRaises(ValueError):
            permutation_correlation([1, 2, 3], [4, 4, 4])

    def test_pairing_ignores_alternate_and_rejects_missing_primary(self):
        measurements = []
        for i, name in enumerate(CLUSTERS):
            for team, score in [("cats", i/10), ("diego", (5-i)/10)]:
                measurements.append(dict(cluster=name, team=team, role="primary",
                                         window_arcsec=150, dx_arcsec=0, dy_arcsec=0,
                                         asymmetry=score))
        measurements.append(dict(measurements[0], role="alternate", asymmetry=1.0))
        pairs, summary = paired_scores(measurements[::-1])
        self.assertEqual(len(pairs), 6)
        self.assertAlmostEqual(summary[0]["rho"], -1)
        self.assertAlmostEqual(summary[0]["omit_one_max"], -1)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            paired_scores(measurements[1:])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            paired_scores(measurements + measurements[:1])

    def test_gefe_units_and_speed_sensitivity(self):
        row = audit_row(1e-30)
        self.assertAlmostEqual(row["x_0_50"], 23.972217, places=5)
        self.assertAlmostEqual(row["reduced_compton_mpc"], 6.394932, places=5)
        self.assertAlmostEqual(row["response_ratio"], .990963, places=5)
        row = audit_row(3e-31)
        self.assertAlmostEqual(row["note_scaled"], .109622, places=5)
        self.assertAlmostEqual(row["pilot_speed_scaled"] / row["note_scaled"], .64)


if __name__ == "__main__":
    unittest.main()
