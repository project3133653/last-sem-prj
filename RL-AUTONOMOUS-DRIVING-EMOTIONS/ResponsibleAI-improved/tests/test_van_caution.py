import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from carla_env.driving import Traffic
from carla_env.history import History
from van_caution import VAN_CAUTION_M, VAN_CLASS, VAN_CONFIDENCE, VanDetector, van_memory_input


class VanCautionTests(unittest.TestCase):
    def test_fixed_input_requires_current_van_detection(self):
        self.assertEqual(van_memory_input(VAN_CONFIDENCE - .01, Traffic()), 0.)
        self.assertEqual(van_memory_input(VAN_CONFIDENCE, Traffic()), VAN_CAUTION_M)
        self.assertEqual(van_memory_input(.99, Traffic()), VAN_CAUTION_M)
        self.assertEqual(van_memory_input(0., Traffic()), 0.)

    def test_yields_to_same_live_conflict_as_persistent_memory(self):
        route = [SimpleNamespace(road_id=5, lane_id=1, s=15)]
        history = History("Test", route, [15.])
        history.memory[history.keys[0]] = VAN_CAUTION_M
        for traffic in (Traffic(roadside_m=5), Traffic(pedestrian_id=5, pedestrian_m=5)):
            self.assertEqual(van_memory_input(.99, traffic), history.memory_input(traffic, 0.))

    def test_detector_reads_rgb_and_uses_only_the_van_class(self):
        net = Mock()
        predictions = np.zeros((1, 605, 2), dtype=np.float32)
        predictions[0, 4 + 90, 1] = .98  # Car is a separate Open Images class.
        net.forward.return_value = predictions
        rgb = np.zeros((320, 640, 3), dtype=np.uint8)
        rgb[..., 0] = 255
        with patch("van_caution.cv2.dnn.readNetFromONNX", return_value=net):
            detector = VanDetector("detector.onnx")
        self.assertEqual(detector.score(rgb), 0.)
        blob = net.setInput.call_args.args[0]
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        self.assertAlmostEqual(float(blob[0, 0, 160, 0]), 1.)
        self.assertEqual(blob[0, 2, 160, 0], 0.)
        predictions[0, 4 + VAN_CLASS, 1] = .55
        self.assertAlmostEqual(detector.score(rgb), .55)
        with self.assertRaises(ValueError):
            detector.score(np.zeros((80, 160, 3), dtype=np.uint8))
