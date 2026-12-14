"""Concurrency regressions for model inference scheduling."""

import threading
import time
import unittest

from jarvis.common.model_scheduler import ModelPriority, ModelScheduler


class TestModelSchedulerConcurrency(unittest.TestCase):
    def test_same_model_calls_do_not_allow_cross_model_overlap(self):
        scheduler = ModelScheduler()
        first_entered = threading.Event()
        release_first = threading.Event()
        second_entered = threading.Event()
        release_second = threading.Event()
        different_model_entered = threading.Event()

        def run_first():
            with scheduler.acquire("qwen", ModelPriority.HIGH_SUPERVISOR):
                first_entered.set()
                release_first.wait(timeout=2)

        def run_second():
            with scheduler.acquire("qwen", ModelPriority.HIGH_SUPERVISOR):
                second_entered.set()
                release_second.wait(timeout=2)

        def run_different_model():
            with scheduler.acquire("research", ModelPriority.STANDARD_AGENT):
                different_model_entered.set()

        first = threading.Thread(target=run_first)
        second = threading.Thread(target=run_second)
        other = threading.Thread(target=run_different_model)
        first.start()
        self.assertTrue(first_entered.wait(timeout=1))
        second.start()
        try:
            # Same-model requests may queue, but must not overwrite the active
            # lease state while the first request is still running.
            self.assertFalse(second_entered.wait(timeout=0.1))
            release_first.set()
            self.assertTrue(second_entered.wait(timeout=1))
            other.start()
            self.assertFalse(different_model_entered.wait(timeout=0.1))
        finally:
            release_first.set()
            release_second.set()
            first.join(timeout=1)
            second.join(timeout=1)
            if other.ident is not None:
                other.join(timeout=1)

        self.assertTrue(different_model_entered.is_set())


if __name__ == "__main__":
    unittest.main()
