from pathlib import Path
import sys
import unittest

MAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MAIN / "ppo_vigilance"), str(MAIN.parent / "ResponsibleAI-improved")]
from crossing_recovery import CLEAR_TICKS, Recovery, WalkerTrack


class CrossingRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.monitor = Recovery()
        self.conflict = WalkerTrack(1, 20., .4, 2., True)
        self.clear = WalkerTrack(1, 20., 3.1, 1., False)

    def test_persistent_loss_cannot_clear_by_timeout_or_progress(self):
        self.monitor.update([self.conflict], 10.)
        self.assertEqual(self.monitor.cap(10., 5.), 2)
        for _ in range(100):
            self.monitor.update([], 15.)
        self.assertEqual(self.monitor.phase, "track_lost")
        self.assertEqual(self.monitor.cap(15., 2.), 0)
        self.monitor.update([], 24.)
        self.assertEqual(self.monitor.cap(24., 0.), 0)
        self.assertEqual(self.monitor.confirmed, 0)

    def test_extra_stop_distance_only_moves_the_unresolved_stop_boundary(self):
        self.monitor.extra_stop_distance_m = 1.
        self.monitor.update([self.conflict], 14.5)
        self.assertEqual(self.monitor.cap(14.5, 0.), 2)
        self.monitor.update([], 14.5)
        unmodified = Recovery()
        unmodified.update([self.conflict], 14.5)
        unmodified.update([], 14.5)
        self.assertEqual(unmodified.cap(14.5, 0.), 1)
        self.assertEqual(self.monitor.cap(14.5, 0.), 0)
        self.assertEqual(self.monitor.cap(13.9, 0.), 1)
        for _ in range(CLEAR_TICKS - 1):
            self.monitor.update([self.clear], 14.5)
        self.assertEqual(self.monitor.confirmed, 0)
        self.assertEqual(self.monitor.cap(14.5, 0.), 0)
        self.monitor.update([self.clear], 14.5)
        self.assertEqual(self.monitor.confirmed, 1)
        self.assertEqual(self.monitor.cap(14.5, 0.), 2)

    def test_reacquired_blockage_resets_confirmation(self):
        self.monitor.update([self.conflict], 15.)
        self.monitor.update([], 15.)
        for _ in range(CLEAR_TICKS - 1):
            self.monitor.update([self.clear], 15.)
        self.monitor.update([self.conflict], 15.)
        self.assertEqual(self.monitor.cap(15., 2.), 0)
        for _ in range(CLEAR_TICKS):
            self.monitor.update([self.clear], 15.)
        self.assertEqual(self.monitor.phase, "clear")
        self.assertEqual(self.monitor.cap(15., 0.), 2)
        self.assertEqual(self.monitor.confirmed, 1)

    def test_following_actor_keeps_pending_conflict(self):
        following = WalkerTrack(2, 22., .5, 1., True)
        self.monitor.update([self.conflict, following], 17.)
        self.monitor.update([following], 17.)
        for _ in range(CLEAR_TICKS):
            self.monitor.update([self.clear], 17.)
        self.assertEqual(self.monitor.confirmed, 1)
        self.assertEqual(self.monitor.phase, "track_lost")
        self.assertEqual(self.monitor.cap(17., 0.), 0)
        self.monitor.reset()
        self.assertEqual(self.monitor.phase, "clear")

    def test_new_conflict_restarts_post_clear_monitoring(self):
        self.monitor.update([self.conflict], 15.)
        for _ in range(CLEAR_TICKS):
            self.monitor.update([self.clear], 15., policy_vigilance=.28)
        self.assertEqual(self.monitor.frames_since_clearance, 0)
        self.assertEqual(self.monitor.clearance_vigilance, .28)
        self.monitor.update([self.clear], 16.)
        self.assertEqual(self.monitor.frames_since_clearance, 1)
        self.assertEqual(self.monitor.clearance_vigilance, .28)
        second = WalkerTrack(2, 22., .3, 1., True)
        self.monitor.update([self.clear, second], 17.)
        self.assertIsNone(self.monitor.frames_since_clearance)
        self.assertEqual(self.monitor.clearance_vigilance, 0.)
        self.assertIn(2, self.monitor.pending)

    def test_inward_motion_does_not_count_as_clear(self):
        self.monitor.update([self.conflict], 15.)
        inward = WalkerTrack(1, 20., 3., -1., False)
        for _ in range(CLEAR_TICKS * 2):
            self.monitor.update([inward], 15.)
        self.assertEqual(self.monitor.confirmed, 0)
        self.assertEqual(self.monitor.phase, "checking_clearance")
