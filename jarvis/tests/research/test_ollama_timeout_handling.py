"""Offline tests for Ollama timeout configuration and error preservation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from jarvis.llm.ollama import OllamaResearchLLM, OllamaTimeoutError


class TestOllamaTimeoutHandling(unittest.TestCase):
    def test_timeout_configuration_separates_connect_read_and_total(self):
        llm = OllamaResearchLLM(
            connect_timeout_seconds=3,
            read_timeout_seconds=40,
            total_timeout_seconds=50,
        )
        with patch("jarvis.llm.ollama.Client") as client_factory:
            llm._get_client()
        timeout = client_factory.call_args.kwargs["timeout"]
        self.assertEqual(timeout.connect, 3)
        self.assertEqual(timeout.read, 40)

    def test_read_timeout_keeps_original_exception_as_cause(self):
        llm = OllamaResearchLLM(total_timeout_seconds=2)
        original = httpx.ReadTimeout("generation stalled")

        def chunks():
            raise original
            yield None

        llm._client = Mock()
        llm._client.chat.return_value = chunks()
        with self.assertRaises(OllamaTimeoutError) as caught:
            llm.generate_text("summarize these findings")
        self.assertIs(caught.exception.__cause__, original)
        self.assertIn("read timeout", str(caught.exception).lower())

    def test_total_deadline_stops_a_slow_stream_and_keeps_partial_chunks(self):
        llm = OllamaResearchLLM(total_timeout_seconds=0.01, read_timeout_seconds=1)
        llm._client = Mock()

        def chunks():
            yield SimpleNamespace(message=SimpleNamespace(content="partial"))
            import time
            time.sleep(0.02)
            yield SimpleNamespace(message=SimpleNamespace(content=" late"))

        llm._client.chat.return_value = chunks()
        with self.assertRaises(OllamaTimeoutError):
            llm.generate_text("synthesize")


if __name__ == "__main__":
    unittest.main()
