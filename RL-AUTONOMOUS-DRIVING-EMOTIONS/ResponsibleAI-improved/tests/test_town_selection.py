import tempfile
import unittest
from pathlib import Path

from carla_env.navigation.local_planner import RoadOption
from carla_env.simulator import town_launcher
from run_common import parser


class TownSelectionTests(unittest.TestCase):
    def test_default_town_unchanged(self):
        for training in (True, False):
            self.assertEqual(parser(training).parse_args([]).town, "Town02")

    def test_town_selection_is_private(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "simulator"
            binary = Path("CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping")
            config = Path("CarlaUE4/Config/DefaultEngine.ini")
            (root / binary.parent).mkdir(parents=True)
            (root / binary).touch()
            (root / config.parent).mkdir()
            original = "GameDefaultMap=/Game/Carla/Maps/Town10HD_Opt.Town10HD_Opt"
            (root / config).write_text(original)
            for town in ("Town03", "Town02"):
                private = Path(folder) / town
                self.assertEqual(town_launcher(root, private, town), private / binary)
                self.assertIn(f"/Maps/{town}.{town}", (private / config).read_text())
                self.assertEqual((root / config).read_text(), original)

    def test_multi_lane_graph_options(self):
        self.assertNotEqual(RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT)
        self.assertEqual(RoadOption.LANEFOLLOW.value, 0)
