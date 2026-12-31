"""
GTSAM Copyright 2010-2026, Georgia Tech Research Corporation,
Atlanta, Georgia 30332-0415
All Rights Reserved

See LICENSE for the license information

Unit tests for the Doppler front end of the GNSS examples.
"""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import gtsam
import numpy as np
from gtsam.examples.gnss import gnss_frontend as frontend

C_LIGHT = 299792458.0  # [m/s]
SATELLITE = 7
CHANGEOVER = 3600.0  # [s] halfway between the two reference times below
DRIFT = 1e-11  # [s/s]
CLOCK_JUMP = 0.065 / C_LIGHT  # [s] median jump of GPS, 6.5 cm


def fake_cssrlib():
    """Stand-in for the optional decoder, with two ephemerides that disagree."""
    package = ModuleType("cssrlib")
    gnss = ModuleType("cssrlib.gnss")
    gnss.timeadd = lambda time, seconds: time + seconds
    gnss.timediff = lambda later, earlier: later - earlier

    ephemeris = ModuleType("cssrlib.ephemeris")
    ephemeris.findeph = lambda ephemerides, time, sat: min(
        (e for e in ephemerides if e.sat == sat), key=lambda e: abs(time - e.toe))
    ephemeris.eph2pos = lambda time, e: (
        np.zeros(3), e.offset + DRIFT * (time - e.toe))
    package.gnss, package.ephemeris = gnss, ephemeris
    return {"cssrlib": package, "cssrlib.gnss": gnss,
            "cssrlib.ephemeris": ephemeris}


class TestDopplerFrontend(unittest.TestCase):
    """The satellite clock drift must not see the jump between ephemerides."""

    def test_drift_across_ephemeris_changeover(self):
        """Both sides of a changeover give the broadcast drift, not the jump."""
        nav = SimpleNamespace(eph=[
            SimpleNamespace(sat=SATELLITE, toe=0.0, offset=1e-4),
            SimpleNamespace(sat=SATELLITE, toe=7200.0,
                            offset=1e-4 + 7200.0 * DRIFT + CLOCK_JUMP)])
        with patch.dict(sys.modules, fake_cssrlib()):
            for time in (CHANGEOVER - 0.25, CHANGEOVER + 0.25):
                drift = frontend._broadcast_clock_drift(nav, time, SATELLITE)
                # A clock offset differenced over 1 s resolves about 1e-5 m/s.
                self.assertAlmostEqual(C_LIGHT * drift, C_LIGHT * DRIFT, 5)

    def test_observations_ignore_clock_jump(self):
        """A jump of the clock offset between two epochs is not a drift."""
        def frame(time, clock):
            record = SimpleNamespace(
                sat=SATELLITE, sys="G", el=1.0, los=np.zeros(3), lam=0.19,
                doppler=0.0, sat_pos=np.zeros(3), sat_vel=np.zeros(3),
                sat_clk=clock, sat_drift=DRIFT)
            return SimpleNamespace(t=time, sats={SATELLITE: record})

        previous = frame(0.0, 1e-4)
        current = frame(1.0, 1e-4 + DRIFT + CLOCK_JUMP)
        data = SimpleNamespace(xyz_ref=np.zeros(3))
        with patch.dict(sys.modules, fake_cssrlib()):
            observation, = frontend.doppler_observations(previous, current, data)
        self.assertEqual(observation.sat_drift, DRIFT)
        self.assertEqual(observation.epoch_args, (1.0, DRIFT))

    def test_example_data_has_no_clock_jumps(self):
        """Over five minutes, broadcast drifts are constant to well below 1 mm/s."""
        with np.load(gtsam.findExampleDataFile(
                "doppler_velocity_example.npz")) as archive:
            satellites = archive["satellite"]
            drift = C_LIGHT * archive["satellite_clock_drift"]
        for sat in np.unique(satellites):
            with self.subTest(satellite=int(sat)):
                self.assertLess(np.ptp(drift[satellites == sat]), 1e-3)


if __name__ == "__main__":
    unittest.main()
