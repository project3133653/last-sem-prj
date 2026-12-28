"""Numerical checks for the Town02 physical occlusion test."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import carla
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfuser_demo"))
from drive import main
from truck_crossing import TRUCK, Visibility, truck_covers_center


class TruckTests(unittest.TestCase):
    def test_occlusion_sequence_counts_once_and_resets(self):
        timeline = Visibility()
        for i, (pixels, truck) in enumerate([(7, False)] * 5 + [(0, True)] * 14 +
                                             [(9, False)] * 4 + [(0, True)] * 10):
            timeline.update(i, pixels, truck)
        self.assertEqual(timeline.events, {"visible": 0, "hidden": 5, "reappeared": 19})
        self.assertEqual(Visibility().events, {})

    def test_visibility_loss_requires_truck_and_no_residual_pixels(self):
        timeline = Visibility()
        for i, (pixels, truck) in enumerate([(0, True)] * 5 + [(8, False)] * 5 +
                                             [(0, False)] * 4 + [(1, True)] * 4 +
                                             [(0, True)] * 2 + [(8, False)] * 3):
            timeline.update(i, pixels, truck)
        self.assertEqual(timeline.events, {"visible": 5})

    def test_camera_ray_must_be_on_truck(self):
        labels = np.zeros((20, 40), dtype=np.uint8)
        labels[10, 20] = TRUCK
        camera = carla.Transform(carla.Location(x=3.))
        self.assertTrue(truck_covers_center(labels, camera, carla.Location(x=10.), 110))
        for location in (carla.Location(x=1.), carla.Location(x=10., y=2.),
                         carla.Location(x=10., y=20.)):
            self.assertFalse(truck_covers_center(labels, camera, location, 110))

    def test_truck_test_rejects_recording_before_startup(self):
        with patch.object(sys, "argv", ["drive.py", "--case", "truck", "--record"]), \
                redirect_stderr(StringIO()), self.assertRaises(SystemExit) as err:
            main()
        self.assertEqual(err.exception.code, 2)
