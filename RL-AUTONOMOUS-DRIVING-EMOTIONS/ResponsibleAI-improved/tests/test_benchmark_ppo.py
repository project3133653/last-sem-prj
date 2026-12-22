import unittest
from unittest.mock import Mock, call, patch

from benchmark_ppo import ROLLOUT, measure


class BenchmarkTests(unittest.TestCase):
    @patch("benchmark_ppo.torch.cuda.synchronize")
    @patch("benchmark_ppo.time.perf_counter", side_effect=[10, 12])
    def test_timed_steps_exclude_warmup_and_include_gpu_completion(self, clock, sync):
        model = Mock()
        model.device.type = "cuda"
        result = measure(model, 4)
        self.assertEqual(model.learn.call_args_list, [
            call(ROLLOUT, callback=None, log_interval=None),
            call(4 * ROLLOUT, callback=None, reset_num_timesteps=False, log_interval=None)])
        self.assertEqual(sync.call_args_list, [call(model.device), call(model.device)])
        self.assertEqual(result["steps_per_second"], 2 * ROLLOUT)

    @patch("benchmark_ppo.torch.cuda.synchronize")
    def test_cpu_uses_trace_without_touching_cuda(self, sync):
        model, trace = Mock(), Mock()
        model.device.type = "cpu"
        measure(model, 1, trace)
        sync.assert_not_called()
        self.assertTrue(all(c.kwargs["callback"] is trace for c in model.learn.call_args_list))
