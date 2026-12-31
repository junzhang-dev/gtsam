"""
GTSAM Copyright 2010-2026, Georgia Tech Research Corporation,
Atlanta, Georgia 30332-0415
All Rights Reserved

See LICENSE for the license information

Unit tests for the PPP front end of the GNSS examples.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from gtsam.examples.gnss import gnss_frontend as frontend


class TestPppFrontend(unittest.TestCase):
    """The ionosphere prior follows the quality that the correction service reports."""

    def test_ionosphere_prior_sigma(self):
        """Keep the reported sigma, with a 1 cm floor and 5 cm when it is missing."""
        reported = np.array([0.20, 0.03, 0.002, np.nan])
        expected = [0.20, 0.03, 0.01, 0.05]
        count = len(reported)
        frame = SimpleNamespace(
            sat=np.arange(1, count + 1), el=np.full(count, 1.0),
            rs=np.tile([2.6e7, 0.0, 0.0], (count, 1)), pos_pred=np.zeros(3),
            y=np.ones((count, 4)), lam=np.full((count, 2), 0.19),
            mu=np.ones((count, 2)), mapfw=np.ones(count), iono_sig=reported)
        data = SimpleNamespace(nf=2, syss=("G",))

        # The optional decoder supplies the geometry, numbering and constants.
        with patch.multiple(
                frontend, create=True, sat2prn=lambda sat: ("G", sat),
                _geodist=lambda sat, receiver: (np.linalg.norm(sat - receiver), None),
                rCST=SimpleNamespace(CLIGHT=299792458.0)):
            observations = list(frontend.undiff_observations(frame, data))

        self.assertEqual(len(observations), 2 * count)
        for observation in observations:
            self.assertAlmostEqual(observation.iono_sig, expected[observation.sat - 1])


if __name__ == "__main__":
    unittest.main()
