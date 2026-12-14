"""Tests for Tavily Search Tool, Key Rotation, and Cooldown."""

import unittest
from unittest.mock import MagicMock, patch
from jarvis.agents.research.search.tavily import TavilySearchTool
from jarvis.agents.research.search.providers import (
    BraveSearchTool, ExaSearchTool, SearXNGSearchTool, ConfiguredSearchTool,
)
from jarvis.agents.research.models import normalize_url, normalize_title
from jarvis.common.exceptions import TavilySearchError


class TestTavilyTool(unittest.TestCase):

    def test_missing_api_key_does_not_return_fabricated_sources(self):
        with patch.dict("os.environ", {}, clear=True):
            tool = TavilySearchTool()

        with self.assertRaisesRegex(TavilySearchError, "API key"):
            tool.search("current research topic")

    def test_mock_prefixed_key_does_not_generate_fabricated_sources(self):
        tool = TavilySearchTool(api_key="tvly-mock-test")
        with patch.object(tool, "_get_client", side_effect=RuntimeError("provider unavailable")) as get_client:
            with self.assertRaisesRegex(TavilySearchError, "Tavily search failed"):
                tool.search("current research topic")

        get_client.assert_called_once_with(api_key="tvly-mock-test")

    def test_configured_timeout_is_passed_to_tavily_and_failure_is_measured(self):
        tool = TavilySearchTool(api_key="tvly-test", timeout=2.5)
        client = MagicMock()
        client.search.return_value = {"results": [{"title": "A", "url": "https://example.com", "content": "B"}]}
        with patch.object(tool, "_get_client", return_value=client):
            response = tool.search("query")
        self.assertEqual(response.results[0].title, "A")
        self.assertEqual(client.search.call_args.kwargs["timeout"], 2.5)
        self.assertEqual(len(tool.call_durations), 1)

        with patch.object(tool, "_get_client", side_effect=TimeoutError("timed out")):
            with self.assertRaises(TavilySearchError):
                tool.search("query")
        self.assertEqual(tool.get_metrics()["total_calls"], 2)
        self.assertEqual(len(tool.call_durations), 2)

    def test_configured_provider_falls_back_only_after_primary_fails(self):
        from jarvis.agents.research.search.tavily import TavilySearchResponse

        primary = MagicMock()
        primary.search.side_effect = TavilySearchError("primary timed out")
        fallback = MagicMock()
        fallback.search.return_value = TavilySearchResponse(query="q", results=[])
        configured = ConfiguredSearchTool(primary, fallback, retries=0)
        result = configured.search("q")
        self.assertEqual(result.query, "q")
        primary.search.assert_called_once_with("q")
        fallback.search.assert_called_once_with("q")
        self.assertEqual(configured.get_metrics()["provider_attempts"], 2)

    def test_configured_provider_caches_successful_identical_queries(self):
        from jarvis.agents.research.search.tavily import TavilySearchResponse, TavilySearchResult

        primary = MagicMock()
        primary.search.return_value = TavilySearchResponse(
            query="same query", results=[TavilySearchResult(title="A", url="https://example.com", content="B")]
        )
        configured = ConfiguredSearchTool(primary, retries=0)
        first = configured.search(" Same   Query ", max_results=2)
        second = configured.search("same query", max_results=2)
        self.assertEqual(len(first.results), 1)
        self.assertEqual(len(second.results), 1)
        primary.search.assert_called_once()
        self.assertEqual(configured.get_metrics()["cache_hits"], 1)

    def test_brave_results_are_normalized_and_timeout_is_applied(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"web":{"results":[{"title":"A","url":"https://example.com","description":"snippet"}]}}'
        )
        tool = BraveSearchTool(api_key="brave-test", timeout=3.0)
        with patch("jarvis.agents.research.search.providers.urlopen", return_value=response) as open_url:
            result = tool.search("test query")
        self.assertEqual(result.results[0].content, "snippet")
        self.assertEqual(open_url.call_args.kwargs["timeout"], 3.0)

    def test_exa_results_are_normalized(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"results":[{"title":"A","url":"https://example.com","highlights":["key evidence"]}]}'
        )
        tool = ExaSearchTool(api_key="exa-test", timeout=2)
        with patch("jarvis.agents.research.search.providers.urlopen", return_value=response) as open_url:
            result = tool.search("test")
        self.assertEqual(result.results[0].content, "key evidence")
        self.assertEqual(open_url.call_args.kwargs["timeout"], 2)

    def test_searxng_results_are_normalized(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"results":[{"title":"A","url":"https://example.com","content":"snippet"}]}'
        )
        tool = SearXNGSearchTool(base_url="https://search.example", timeout=4)
        with patch("jarvis.agents.research.search.providers.urlopen", return_value=response) as open_url:
            result = tool.search("test query")
        self.assertEqual(result.results[0].content, "snippet")
        self.assertIn("format=json", open_url.call_args.args[0].full_url)

    def test_key_rotation_and_cooldown(self):
        tool = TavilySearchTool(api_key="tvly-mock-1")
        tool._api_keys = ["tvly-mock-1", "tvly-mock-2", "tvly-mock-3"]

        self.assertEqual(tool.current_key_index, 0)
        tool._mark_key_in_cooldown(0, cooldown_sec=600.0)

        # Key 0 should be unavailable
        self.assertFalse(tool._is_key_available(0))
        self.assertTrue(tool._is_key_available(1))

        # Rotate should move to key 1
        tool.rotate_key()
        self.assertEqual(tool.current_key_index, 1)

    def test_url_and_title_deduplication(self):
        url1 = "https://www.example.com/page?utm_source=twitter&utm_medium=social"
        url2 = "https://example.com/page/"
        self.assertEqual(normalize_url(url1), "https://example.com/page")
        self.assertEqual(normalize_url(url2), "https://example.com/page")

        t1 = "Amazon Web Services - Wikipedia"
        t2 = "Amazon Web Services"
        self.assertEqual(normalize_title(t1), normalize_title(t2))


if __name__ == "__main__":
    unittest.main()
