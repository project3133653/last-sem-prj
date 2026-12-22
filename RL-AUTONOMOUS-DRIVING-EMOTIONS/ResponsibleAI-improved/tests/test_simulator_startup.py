import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from carla_env.simulator import simulator


class SimulatorStartupTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = SimpleNamespace(output_dir=self.root, town="Town02", port=2010)

        def mock_object(name):
            patcher = patch("carla_env.simulator." + name)
            self.addCleanup(patcher.stop)
            return patcher.start()

        self.ports = mock_object("_check_ports")
        mock_object("town_launcher")
        mock_object("socket.socket").return_value.__enter__.return_value.connect_ex.return_value = 0
        mock_object("os.killpg").side_effect = ProcessLookupError
        self.launch = mock_object("subprocess.Popen")
        self.launch.return_value.poll.return_value = None
        self.client = mock_object("carla.Client").return_value

    def test_world_timeout_relaunches_once_then_propagates_training_error(self):
        world = Mock()
        world.get_map.return_value.name = "Carla/Maps/Town02"
        self.client.get_world.side_effect = [RuntimeError("time-out of 30000ms"), world]
        with self.assertRaisesRegex(RuntimeError, "training failed"):
            with simulator(self.args) as (_, loaded):
                self.assertIs(loaded, world)
                self.assertEqual(self.launch.return_value.wait.call_count, 1)
                raise RuntimeError("training failed")
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(self.launch.return_value.wait.call_count, 2)
        self.assertTrue((self.root / "server.startup-1.log").exists())
        self.assertTrue((self.root / "server.log").exists())

    def test_repeated_crash_stops_after_second_launch(self):
        self.launch.return_value.poll.return_value = -11
        with self.assertRaisesRegex(RuntimeError, "startup failed twice"):
            with simulator(self.args):
                self.fail("Unexpected simulator session")
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(self.launch.return_value.wait.call_count, 2)

    def test_busy_port_fails_before_launch(self):
        self.ports.side_effect = RuntimeError("Port in use")
        with self.assertRaisesRegex(RuntimeError, "Port in use"):
            with simulator(self.args):
                self.fail("Unexpected simulator session")
        self.launch.assert_not_called()
