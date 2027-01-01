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
DRIFT = 1e-11  # True satellite clock drift [s/s]
JUMP = 0.065 / C_LIGHT  # Clock step between two ephemerides [s], 6.5 cm


def fake_cssrlib():
    """Small stand-in for cssrlib, the optional package that reads GNSS files."""
    gnss, ephemeris = ModuleType("cssrlib.gnss"), ModuleType("cssrlib.ephemeris")
    gnss.timeadd = lambda time, seconds: time + seconds
    gnss.timediff = lambda later, earlier: later - earlier
    # Use the ephemeris with the nearest reference time, as cssrlib does.
    ephemeris.findeph = lambda ephemerides, time, sat: min(
        ephemerides, key=lambda e: abs(time - e.toe))
    ephemeris.eph2pos = lambda time, e: (None, DRIFT * time + e.step)
    return {"cssrlib": ModuleType("cssrlib"), "cssrlib.gnss": gnss,
            "cssrlib.ephemeris": ephemeris}


class TestDopplerFrontend(unittest.TestCase):
    """A change of ephemeris must not look like a satellite clock drift."""

    def test_drift_across_ephemeris_change(self):
        """The two epochs use different ephemerides. The drift must stay correct."""
        # The change happens at 3600 s, halfway between the reference times.
        nav = SimpleNamespace(eph=[SimpleNamespace(toe=0.0, step=0.0),
                                   SimpleNamespace(toe=7200.0, step=JUMP)])

        def epoch(time, clock):
            satellite = SimpleNamespace(
                sat=7, sys="G", el=1.0, los=None, lam=0.19, doppler=0.0,
                sat_pos=None, sat_vel=None, sat_clk=clock,
                sat_drift=frontend._broadcast_clock_drift(nav, time, 7))
            return SimpleNamespace(t=time, sats={7: satellite})

        with patch.dict(sys.modules, fake_cssrlib()):
            previous = epoch(3599.5, DRIFT * 3599.5)
            current = epoch(3600.5, DRIFT * 3600.5 + JUMP)
            observation, = frontend.doppler_observations(
                previous, current, SimpleNamespace(xyz_ref=None))
        self.assertAlmostEqual(C_LIGHT * observation.sat_drift, C_LIGHT * DRIFT, 5)

    def test_example_data_has_no_clock_jumps(self):
        """In five minutes, each satellite's drift changes by less than 1 mm/s."""
        with np.load(gtsam.findExampleDataFile(
                "doppler_velocity_example.npz")) as archive:
            satellites = archive["satellite"]
            drift = C_LIGHT * archive["satellite_clock_drift"]
        for sat in np.unique(satellites):
            with self.subTest(satellite=int(sat)):
                self.assertLess(np.ptp(drift[satellites == sat]), 1e-3)


if __name__ == "__main__":
    unittest.main()
