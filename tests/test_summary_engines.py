"""Tavily / DeepSeek 请求报文、摘要归属和外部 JSON 边界。"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
import unittest

from provider_http import response_context, session_context

from plugins.google_search_plugin.config import EnginesSection, SearchBackendSection
from plugins.google_search_plugin.pipelines.engine_chain import EngineChain
from plugins.google_search_plugin.pipelines.search_pipeline import SearchPipeline
from plugins.google_search_plugin.search_engines.deepseek import DeepSeekEngine
from plugins.google_search_plugin.search_engines.exa import ExaEngine
from plugins.google_search_plugin.search_engines.tavily import TavilyEngine


def _entry(name: str) -> dict:
    return {"title": name, "url": f"https://example.com/{name}", "content": f"body {name}"}


class SummaryEngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_error_invalidates_explanations_and_partial_sources(self) -> None:
        failure = {"type": "web_search_tool_result_error", "error_code": "private-detail"}
        for error_block in (
            {"type": "web_search_tool_result", "content": failure},
            {"type": "web_search_tool_result", "content": [_entry("b"), failure]},
            failure,
        ):
            blocks = [
                {"type": "text", "text": "private-explanation"},
                {"type": "web_search_tool_result", "content": [_entry("a")]},
                error_block,
            ]
            context, session = session_context(response_context({"content": blocks}))
            client = DeepSeekEngine({"api_keys": ["first", "second"]})
            with (
                self.subTest(block=error_block),
                patch("aiohttp.ClientSession", return_value=context),
                self.assertLogs(DeepSeekEngine.__module__, level="WARNING") as logs,
            ):
                self.assertEqual(await client.search("q", 1), [])
            self.assertNotIn("private-", "".join(logs.output))
            session.post.assert_called_once()

    async def test_provider_errors_fall_through_and_are_not_cached_as_answers(self) -> None:
        error = {"type": "web_search_tool_result_error", "error_code": "private-detail"}
        blocks = [
            {"type": "web_search_tool_result", "content": error},
            {"type": "text", "text": "private-explanation"},
        ]
        for name, client, payload in (
            ("deepseek", DeepSeekEngine, {"content": blocks}),
            ("exa", ExaEngine, {"error": "private-detail", "results": [_entry("a")]}),
        ):
            backend = SearchBackendSection(engine_order=[name, "bing"])
            engines = EnginesSection(**{f"{name}_enabled": True, f"{name}_api_keys": ["private-key"]})
            chain = EngineChain(engines, backend)
            chain.bing.search = AsyncMock(return_value=[])
            pipeline = SearchPipeline(
                backend_cfg=backend, engine_chain=chain, content_fetcher=AsyncMock(), llm_runner=AsyncMock()
            )
            self.addAsyncCleanup(pipeline.aclose)
            context, session = session_context(response_context(payload), response_context(payload))
            with (
                self.subTest(provider=name),
                patch("aiohttp.ClientSession", return_value=context),
                self.assertLogs(client.__module__, level="WARNING") as logs,
            ):
                for _ in range(3):
                    self.assertNotIn("private-", await pipeline.run("question"))
            self.assertNotIn("private-", "".join(logs.output))
            self.assertEqual(session.post.call_count, 2)
            self.assertEqual(chain.bing.search.await_count, 3)
            self.assertEqual(chain._circuits[name].failures, 2)

    async def test_blank_query_or_malformed_container_does_not_spend_another_key(self) -> None:
        for engine_class, field in ((TavilyEngine, "results"), (DeepSeekEngine, "content")):
            with self.subTest(engine_class=engine_class.__name__):
                engine = engine_class({"api_keys": ["first", "second"]})
                context, session = session_context(response_context({field: None}))
                with patch("aiohttp.ClientSession", return_value=context):
                    self.assertEqual(await engine.search("  ", 1), [])
                    self.assertEqual(await engine.search("test", 1), [])
                session.post.assert_called_once()

    async def test_tavily_uses_consistent_default_limit_and_separate_topic_for_each_request(self) -> None:
        rows = [None, {"title": 1234, "url": "https://invalid.example"}, _entry("a"), _entry("b"), _entry("c")]
        rows[2]["raw_content"] = "a\n\nb"
        body = {"results": rows, "answer": "  remote answer  "}
        client = TavilyEngine({"api_keys": ["token"], "topic": "news", "max_results": 2})
        context, session = session_context(*(response_context(body) for _ in range(3)))
        with patch("aiohttp.ClientSession", return_value=context):
            for topic, count in ((None, 0), ("general", -1), ("  ", 100)):
                results = await client.search(" question ", count, topic=topic)
                self.assertEqual([entry.rank for entry in results], [-1, 0, 1])
                self.assertEqual(results[0].content, "remote answer")
                self.assertEqual(results[0].url, "")
                self.assertEqual(results[1].content, "a\n\nb")
        payloads = [call.kwargs["json"] for call in session.post.call_args_list]
        self.assertEqual([payload.get("topic") for payload in payloads], ["news", "general", None])
        self.assertTrue(all(p["query"] == "question" and p["max_results"] == 2 for p in payloads))
        self.assertTrue(all(p["api_key"] == "token" for p in payloads))
        self.assertNotIn("X-API-Key", session.post.call_args.kwargs["headers"])

    async def test_deepseek_keeps_final_answer_after_limit_and_contiguous_source_ranks(self) -> None:
        blocks = [
            {"type": "web_search_tool_result", "content": [None, _entry("a"), _entry("a")]},
            {"type": "text", "text": 123},
            {"type": "web_search_tool_result", "content": [{"web_search_result": _entry("b")}, _entry("c")]},
            {"type": "text", "text": "last answer"},
        ]
        client = DeepSeekEngine(
            {"api_keys": ["token"], "max_results": 2, "base_url": "https://gateway.example/anthropic"}
        )
        context, session = session_context(response_context({"content": blocks}))
        with patch("aiohttp.ClientSession", return_value=context):
            results = await client.search("  question  ", 0)
        self.assertEqual([entry.title for entry in results], ["DeepSeek Summary", "a", "b"])
        self.assertEqual([entry.rank for entry in results], [-1, 0, 1])
        self.assertEqual(results[0].url, "")
        self.assertEqual(results[0].content, "last answer")
        args, kwargs = session.post.call_args
        self.assertEqual(args, ("https://gateway.example/anthropic/v1/messages",))
        self.assertEqual(kwargs["json"]["messages"], [{"role": "user", "content": "question"}])
        self.assertEqual(kwargs["headers"]["x-api-key"], "token")
        self.assertEqual(kwargs["headers"]["anthropic-version"], "2023-06-01")
        self.assertFalse(kwargs["allow_redirects"])

    async def test_deepseek_rejects_unsafe_override_before_sending_credentials(self) -> None:
        for base in ("http://example.com", "https://a:b@example.com", "https://example.com?query", "not a URL"):
            with self.subTest(base=base), patch("aiohttp.ClientSession", side_effect=AssertionError("network")):
                self.assertEqual(await DeepSeekEngine({"api_keys": ["token"], "base_url": base}).search("q", 1), [])

    async def test_service_failure_log_excludes_body_and_headers(self) -> None:
        for engine_class in (TavilyEngine, DeepSeekEngine):
            with self.subTest(engine_class=engine_class.__name__):
                engine = engine_class({"api_keys": ["private-key", "private-another"]})
                provider_failure = response_context(status=502, raw="private-body" * 10000)
                context, session = session_context(provider_failure)
                with (
                    patch("aiohttp.ClientSession", return_value=context),
                    self.assertLogs(engine_class.__module__, level="WARNING") as captured,
                ):
                    self.assertEqual(await engine.search("private-query", 1), [])
                output = "\n".join(captured.output)
                self.assertIn("502", output)
                self.assertNotIn("private-", output)
                self.assertLess(len(output), 512)
                provider_failure.__aenter__.return_value.content.iter_chunked.assert_not_called()
                session.post.assert_called_once()
