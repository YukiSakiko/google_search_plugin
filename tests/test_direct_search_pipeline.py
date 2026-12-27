"""Offline regressions for API search direct output and engine fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch
import asyncio
import unittest

from provider_http import response_context, session_context

from plugins.google_search_plugin.config import EnginesSection, SearchBackendSection
from plugins.google_search_plugin.pipelines.engine_chain import EngineChain, SearchResponse
from plugins.google_search_plugin.pipelines.llm_runner import LLMCallError
from plugins.google_search_plugin.pipelines.search_pipeline import SearchPipeline, _format_direct_results
from plugins.google_search_plugin.search_engines.base import SearchResult
from plugins.google_search_plugin.search_engines.registry import EngineSpec

_ENGINE_NAMES = (
    "deepseek",
    "tavily",
    "webz",
    "anysearch",
    "exa",
    "keenable",
    "you",
    "you_news",
    "google",
    "bing",
    "duckduckgo",
    "sogou",
)
_PIPELINE_MODULE = "plugins.google_search_plugin.pipelines.search_pipeline"


def _result(title: str = "Search title", **fields: object) -> SearchResult:
    values = {
        "title": title,
        "url": "https://example.com/article",
        "snippet": "Search snippet",
        "abstract": "Search abstract",
        "content": "Search content",
    }
    values.update(fields)
    return SearchResult(**values)


def _pipeline(
    engine_name: str,
    results: list[SearchResult],
    *,
    fetch_content: bool = True,
) -> tuple[SearchPipeline, SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    engines = SimpleNamespace(
        search_with_fallback=AsyncMock(return_value=SearchResponse(results, engine_name)),
    )
    fetcher = SimpleNamespace(
        fetch_batch=AsyncMock(return_value=results),
    )
    llm = SimpleNamespace(generate=AsyncMock(return_value="Model-generated summary"))
    pipeline = SearchPipeline(
        backend_cfg=SearchBackendSection(max_results=7, fetch_content=fetch_content),
        engine_chain=engines,
        content_fetcher=fetcher,
        llm_runner=llm,
    )
    return pipeline, engines, fetcher, llm


class DirectSearchPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_bot_name_is_resolved_only_for_uncached_summaries_without_an_explicit_name(self) -> None:
        resolve = AsyncMock(return_value="configured bot")
        _, engines, fetcher, llm = _pipeline("webz", [_result()])
        pipeline = SearchPipeline(
            backend_cfg=SearchBackendSection(),
            engine_chain=engines,
            content_fetcher=fetcher,
            llm_runner=llm,
            resolve_bot_name=resolve,
        )
        self.addAsyncCleanup(pipeline.aclose)
        await pipeline.run("direct")
        resolve.assert_not_awaited()
        engines.search_with_fallback.return_value = SearchResponse([_result()], "bing")
        await pipeline.run("summary", bot_name="other bot")
        resolve.assert_not_awaited()
        await pipeline.run("summary")
        self.assertIn("configured bot", llm.generate.await_args.args[0])
        await pipeline.run("summary")
        resolve.assert_awaited_once()
        pipeline.clear_cache()
        await pipeline.run("summary")
        self.assertEqual(resolve.await_count, 2)

    async def test_concurrent_queries_share_one_search_and_summary_but_not_another_context(self) -> None:
        pipeline, engines, _, llm = _pipeline("bing", [_result()])
        self.addAsyncCleanup(pipeline.aclose)
        answers = await asyncio.gather(*(pipeline.run(" question ", bot_name="bot") for _ in range(10)))
        self.assertEqual(answers, ["Model-generated summary"] * 10)
        self.assertEqual(await pipeline.run("question", bot_name="bot"), answers[0])
        self.assertEqual(engines.search_with_fallback.await_count, 1)
        self.assertEqual(llm.generate.await_count, 1)
        await pipeline.run("Question", bot_name="bot")
        await pipeline.run("question", bot_name="another bot")
        await pipeline.run("question", bot_name="bot", tavily_topic_override="news")
        self.assertEqual(engines.search_with_fallback.await_count, 4)
        self.assertEqual(llm.generate.await_count, 4)

    async def test_misses_and_degraded_answers_are_not_cached(self) -> None:
        pipeline, engines, _, llm = _pipeline("bing", [_result()])
        self.addAsyncCleanup(pipeline.aclose)
        success = SearchResponse([_result()], "bing")
        engines.search_with_fallback.side_effect = [SearchResponse([], ""), success, success, success]
        llm.generate.side_effect = [LLMCallError("failed"), "   ", "recovered"]
        self.assertIn("没有找到", await pipeline.run("q", bot_name="bot"))
        self.assertIn("暂时不可用", await pipeline.run("q", bot_name="bot"))
        self.assertIn("暂时不可用", await pipeline.run("q", bot_name="bot"))
        for _ in range(2):
            self.assertEqual(await pipeline.run("q", bot_name="bot"), "recovered")
        self.assertEqual(engines.search_with_fallback.await_count, 4)

    async def test_cache_weight_limit_does_not_truncate_a_large_direct_answer(self) -> None:
        content = "汉" * 1_100_000 + "last line"
        pipeline, engines, _, _ = _pipeline("keenable", [_result(content=content)])
        pipeline._backend.max_total_direct_chars = 0
        self.addAsyncCleanup(pipeline.aclose)
        for _ in range(3):
            answer = await pipeline.run("q", bot_name="bot")
            self.assertTrue(answer.endswith(content))
        engines.search_with_fallback.assert_awaited_once()
        self.assertTrue((await pipeline.run("other", bot_name="bot")).endswith(content))
        self.assertTrue((await pipeline.run("q", bot_name="bot")).endswith(content))
        self.assertEqual(engines.search_with_fallback.await_count, 3)

    async def test_direct_budget_keeps_whole_results_and_limits_single_oversized_answer(self):
        row = _result("List [API]", content="片" * 13_000, published_at="2026-11-01")
        pipeline, _, fetcher, llm = _pipeline("webz", [row, row])
        self.addAsyncCleanup(pipeline.aclose)
        answer = await pipeline.run("q")
        self.assertIn(r"[List \[API\]]", answer)
        self.assertEqual(answer.count("片"), 13_000)
        self.assertEqual(answer.count("发布时间"), 1)
        fetcher.fetch_batch.assert_not_awaited()
        llm.generate.assert_not_awaited()
        for size in (1, 24, 70, 250, 24_000):
            capped = _format_direct_results([_result(content="大" * 25_000)], max_total_chars=size)
            self.assertLessEqual(len(capped), size)
            if size > 100:
                self.assertTrue(capped.endswith("..."))
                self.assertIn("https://example.com/article", capped)

    async def test_tavily_direct_answer_requires_opt_in_and_nonblank_answer(self):
        summary = _result("Tavily Summary", url="", rank=-1, content="Inline")
        pipeline, engines, fetcher, llm = _pipeline("tavily", [summary, _result("a[b]c")])
        pipeline._backend.prefer_tavily_answer = True
        self.addAsyncCleanup(pipeline.aclose)
        answer = await pipeline.run("one")
        self.assertTrue(answer.startswith("Inline"))
        self.assertIn(r"[a\[b\]c]", answer)
        fetcher.fetch_batch.assert_not_awaited()
        llm.generate.assert_not_awaited()
        engines.search_with_fallback.return_value = SearchResponse([_result()], "tavily")
        self.assertEqual(await pipeline.run("two"), "Model-generated summary")
        llm.generate.assert_awaited_once()

    async def test_direct_answers_and_degraded_sources_share_the_total_budget(self):
        rows = [_result("标题" + "a" * 5000, url=f"https://example.org/{i}") for i in range(10)]
        for name in ("tavily", "deepseek", "bing"):
            summary = _result("Summary", url="", rank=-1, content="服务商答案")
            pipeline, _, _, llm = _pipeline(name, rows if name == "bing" else [summary, *rows])
            self.addAsyncCleanup(pipeline.aclose)
            pipeline._backend.prefer_tavily_answer = True
            llm.generate.return_value = ""
            for size in (1, 5, 20, 24_000, 0):
                with self.subTest(engine=name, size=size):
                    pipeline._backend.max_total_direct_chars = size
                    text = await pipeline.run(str(size))
                    self.assertTrue(text)
                    if size:
                        self.assertLessEqual(len(text), size)
                    count = 10 if name == "bing" else 8
                    if size:
                        count = 4 if size == 24_000 else 0
                    self.assertEqual(text.count("https://"), count)
                    for row in rows[:count]:
                        self.assertIn(row.title, text)
                        self.assertIn(row.url, text)
                    if name != "bing":
                        self.assertEqual("【参考来源】" in text, count > 0)
                        if not size or size >= 5:
                            self.assertTrue(text.startswith("服务商答案"))

    async def test_inline_budget_counts_markdown_escapes_and_never_splits_source_links(self):
        summary = _result("Summary", url="", rank=-1, content="Answer")
        small = _result("A [B]", url="https://example.org/small")
        large = _result("x" * 200, url="https://example.org/long")
        pipeline, _, _, _ = _pipeline("deepseek", [summary, large, small])
        self.addAsyncCleanup(pipeline.aclose)
        exact = "Answer\n\n【参考来源】：\n1. [A \\[B\\]](https://example.org/small)"
        pipeline._backend.max_total_direct_chars = len(exact)
        self.assertEqual(await pipeline.run("fits"), exact)
        pipeline._backend.max_total_direct_chars -= 1
        self.assertEqual(await pipeline.run("too long"), "Answer")
        pipeline._backend.max_total_direct_chars = 5
        self.assertEqual(await pipeline.run("truncate"), "An...")

    async def test_delayed_session_close_does_not_mix_concurrent_tavily_answers(self) -> None:
        backend = SearchBackendSection(engine_order=["tavily"])
        chain = EngineChain(EnginesSection(tavily_enabled=True, tavily_api_keys=["test-token"]), backend)
        closing = asyncio.Event()
        released = asyncio.Event()

        async def hold_first_exit(*_):
            closing.set()
            await released.wait()

        def session_for(key: str) -> MagicMock:
            body = {"answer": f"answer {key}", "results": [{"title": key, "url": f"https://example.com/{key}"}]}
            return session_context(response_context(body))[0]

        first = session_for("first")
        first.__aexit__.side_effect = hold_first_exit
        with patch("aiohttp.ClientSession", side_effect=[first, session_for("second")]):
            pending = asyncio.create_task(chain.search_with_fallback("first", 1))
            try:
                await asyncio.wait_for(closing.wait(), 1)
                second_response = await chain.search_with_fallback("second", 1)
            finally:
                released.set()
            first_response = await pending
        self.assertEqual(first_response.inline_answer, "answer first")
        self.assertEqual(second_response.inline_answer, "answer second")

    async def test_new_engines_directly_return_content_and_links_without_fetch_or_llm(self) -> None:
        results = [
            _result("Content title", content="First line\nSecond line"),
            _result("Abstract title", url="https://example.com/abstract", content="", abstract="Abstract fallback"),
            _result(
                "Snippet title", url="https://example.com/snippet", content="", abstract="", snippet="Snippet fallback"
            ),
            _result("Title only", url="https://example.com/title", content="", abstract="", snippet=""),
        ]
        for engine_name in ("anysearch", "exa", "keenable", "webz"):
            for fetch_content in (False, True):
                with self.subTest(engine=engine_name, fetch_content=fetch_content):
                    pipeline, engines, fetcher, llm = _pipeline(engine_name, results, fetch_content=fetch_content)
                    with patch(
                        f"{_PIPELINE_MODULE}.build_summarize_prompt",
                        side_effect=AssertionError("Direct API results must not build an LLM prompt"),
                    ):
                        answer = await pipeline.run("Original question", bot_name="Test bot")
                    for result in results:
                        self.assertIn(result.title, answer)
                        self.assertIn(result.url, answer)
                    self.assertIn("First line\nSecond line", answer)
                    self.assertIn("Abstract fallback", answer)
                    self.assertIn("Snippet fallback", answer)
                    self.assertNotIn("Model-generated summary", answer)
                    engines.search_with_fallback.assert_awaited_once_with("Original question", 7, tavily_topic=None)
                    fetcher.fetch_batch.assert_not_awaited()
                    llm.generate.assert_not_awaited()

    async def test_no_results_returns_the_existing_message_without_processing(self) -> None:
        pipeline, _, fetcher, llm = _pipeline("", [])
        answer = await pipeline.run("Original question", bot_name="Test bot")
        self.assertIn("Original question", answer)
        self.assertIn("没有找到", answer)
        fetcher.fetch_batch.assert_not_awaited()
        llm.generate.assert_not_awaited()

    async def test_direct_output_applies_per_result_content_limit_only_when_positive(self) -> None:
        for engine_name in ("anysearch", "exa"):
            for limit in (5, 0):
                with self.subTest(engine=engine_name, limit=limit):
                    result = _result(content="1234567890")
                    pipeline, _, fetcher, llm = _pipeline(engine_name, [result])
                    pipeline._backend.max_content_length = limit
                    answer = await pipeline.run("question", bot_name="Test bot")
                    if limit > 0:
                        self.assertIn("12345...", answer)
                        self.assertNotIn("67890", answer)
                    else:
                        self.assertIn("1234567890", answer)
                    self.assertIn(result.title, answer)
                    self.assertIn(result.url, answer)
                    fetcher.fetch_batch.assert_not_awaited()
                    llm.generate.assert_not_awaited()

    async def test_keenable_and_webz_return_whole_snippets_even_with_a_short_page_limit(self) -> None:
        snippet = "first paragraph\n\n" + "long text " * 600 + "answer at the end"
        result = _result(content="", abstract=snippet, snippet=snippet)
        for engine_name in ("keenable", "webz"):
            with self.subTest(engine=engine_name):
                pipeline, _, fetcher, llm = _pipeline(engine_name, [result])
                pipeline._backend.max_content_length = 100
                answer = await pipeline.run("question", bot_name="Test bot")
                self.assertEqual(answer, f"1. [{result.title}]({result.url})\n{snippet}")
                fetcher.fetch_batch.assert_not_awaited()
                llm.generate.assert_not_awaited()

    async def test_webz_direct_output_preserves_publication_time_and_timezone(self) -> None:
        published_at = "2026-11-20T08:30:00+08:00"
        result = _result(published_at=published_at)
        pipeline, _, fetcher, llm = _pipeline("webz", [result])
        answer = await pipeline.run("question", bot_name="Test bot")
        self.assertEqual(answer, f"1. [{result.title}]({result.url})\n发布时间：{published_at}\n{result.content}")
        fetcher.fetch_batch.assert_not_awaited()
        llm.generate.assert_not_awaited()

    async def test_webz_http_results_reach_the_pipeline_with_full_text_and_date(self) -> None:
        text = "Opening paragraph\n\n" + "News detail. " * 500 + "Final fact."
        published_at = "2026-11-20T08:30:00+08:00"
        row = {
            "article": {"title": "News", "url": "https://example.com/news", "published_at": published_at},
            "chunk": {"text": text},
        }
        context, session = session_context(response_context({"results": [row]}))
        backend = SearchBackendSection(default_engine="webz", max_results=1, max_content_length=30, fetch_content=True)
        options = {f"{name}_enabled": name == "webz" for name in _ENGINE_NAMES}
        chain = EngineChain(EnginesSection(**options, webz_api_keys=["fixture-only-token"]), backend)
        fetcher = SimpleNamespace(fetch_batch=AsyncMock())
        llm = SimpleNamespace(generate=AsyncMock())
        pipeline = SearchPipeline(backend_cfg=backend, engine_chain=chain, content_fetcher=fetcher, llm_runner=llm)
        with patch("aiohttp.ClientSession", return_value=context):
            answer = await pipeline.run("recent news", bot_name="Test bot")
        self.assertEqual(answer, f"1. [News](https://example.com/news)\n发布时间：{published_at}\n{text}")
        self.assertEqual(session.post.call_count, 1)
        self.assertEqual(session.post.call_args.kwargs["json"]["k"], 1)
        fetcher.fetch_batch.assert_not_awaited()
        llm.generate.assert_not_awaited()

    async def test_deepseek_summary_still_returns_directly_with_external_references(self) -> None:
        summary = _result("DeepSeek Summary", url="", content="DeepSeek server answer", rank=-1)
        source = _result()
        pipeline, _, fetcher, llm = _pipeline("deepseek", [summary, source])
        answer = await pipeline.run("Original question", bot_name="Test bot")
        self.assertTrue(answer.startswith("DeepSeek server answer"))
        self.assertIn(source.title, answer)
        self.assertIn(source.url, answer)
        fetcher.fetch_batch.assert_not_awaited()
        llm.generate.assert_not_awaited()

    async def test_tavily_includes_inline_answer_in_summary_without_fetching_sources(self) -> None:
        results = [
            _result("Tavily Summary", url="", rank=-1, abstract="Inline answer", content="Inline answer"),
            _result(),
        ]
        pipeline, engines, fetcher, llm = _pipeline("tavily", results)
        answer = await pipeline.run("Original question", bot_name="Test bot", tavily_topic_override="general")
        self.assertEqual(answer, "Model-generated summary")
        engines.search_with_fallback.assert_awaited_once_with("Original question", 7, tavily_topic="general")
        self.assertIn("Inline answer", llm.generate.await_args.args[0])
        fetcher.fetch_batch.assert_not_awaited()
        llm.generate.assert_awaited_once()

    async def test_existing_web_engines_keep_configured_fetch_and_summary_behavior(self) -> None:
        for engine_name in ("bing", "you"):
            for fetch_content in (False, True):
                with self.subTest(engine=engine_name, fetch_content=fetch_content):
                    results = [_result(content="")]
                    pipeline, _, fetcher, llm = _pipeline(engine_name, results, fetch_content=fetch_content)
                    self.assertEqual(
                        await pipeline.run("Original question", bot_name="Test bot"),
                        "Model-generated summary",
                    )
                    if fetch_content:
                        fetcher.fetch_batch.assert_awaited_once_with(results, last_success_engine=engine_name)
                    else:
                        fetcher.fetch_batch.assert_not_awaited()
                    llm.generate.assert_awaited_once()

    async def test_you_livecrawl_text_is_available_without_another_request(self) -> None:
        for enabled in (False, True):
            with self.subTest(fetch_content=enabled):
                live = _result(content="A fact from livecrawl")
                pipeline, _, fetcher, llm = _pipeline("you", [live], fetch_content=enabled)
                await pipeline.run("original", bot_name="bot")
                self.assertIn(live.content, llm.generate.await_args.args[0])
                fetcher.fetch_batch.assert_not_awaited()

    async def test_crawl_only_missing_bodies_in_first_five_and_keep_result_order(self) -> None:
        results = [_result(f"Item {i}", url=f"https://example.com/{i}", content="") for i in range(7)]
        results[1].content = "A supplied body"
        pipeline, _, fetcher, llm = _pipeline("you", results)

        async def add_content(missing, **_):
            for item in missing:
                item.content = f"Fetched {item.title}"
            return missing

        fetcher.fetch_batch.side_effect = add_content
        await pipeline.run("original", bot_name="bot")
        fetcher.fetch_batch.assert_awaited_once_with([results[0], *results[2:5]], last_success_engine="you")
        prompt = llm.generate.await_args.args[0]
        self.assertIn("Fetched Item 4", prompt)
        self.assertIn("A supplied body", prompt)
        self.assertLess(prompt.index("Item 1"), prompt.index("Item 2"))
        self.assertIn("Item 6", prompt)

    async def test_empty_or_failed_llm_uses_links_without_returning_private_body(self) -> None:
        for response in ("", "  ", LLMCallError("redacted failure")):
            with self.subTest(response=type(response).__name__):
                result = _result(content="private body")
                pipeline, _, _, llm = _pipeline("bing", [result])
                llm.generate.side_effect = [response]
                answer = await pipeline.run("original", bot_name="bot")
                self.assertIn(result.url, answer)
                self.assertNotIn("private body", answer)
                self.assertNotIn("redacted failure", answer)


class NewEngineFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_attempted_engines_are_constructed_and_clients_are_reused(self) -> None:
        backend = SearchBackendSection(engine_order=["exa", "bing", "sogou"], content_timeout=8)
        transport, workers = Mock(), Mock()
        instances = []

        def create(spec, config):
            instances.append((spec.module, config))
            return SimpleNamespace(search=AsyncMock(return_value=[_result()]))

        with patch.object(EngineSpec, "create", create):
            chain = EngineChain(EnginesSection(exa_enabled=False), backend, transport=transport, workers=workers)
            self.assertEqual(instances, [])
            self.assertEqual(await chain.search_with_fallback("  ", 1), ([], ""))
            self.assertEqual(instances, [])
            await chain.search_with_fallback("first", 2)
            await chain.search_with_fallback("second", 2)
            self.assertIs(chain.get_engine("bing"), chain.bing)
            self.assertEqual([name for name, _ in instances], ["bing"])
            self.assertIs(instances[0][1]["_transport"], transport)
            self.assertIs(instances[0][1]["_workers"], workers)
            chain.get_engine("you_contents")
            self.assertEqual(instances[1][1]["timeout"], 8)
            with self.assertRaises(AttributeError):
                _ = chain.not_an_engine

    async def test_unavailable_optional_client_does_not_block_the_next_engine(self) -> None:
        backend = SearchBackendSection(engine_order=["duckduckgo", "bing"])
        chain = EngineChain(EnginesSection(), backend)
        bing = SimpleNamespace(search=AsyncMock(return_value=[_result()]))
        with patch.object(EngineSpec, "create", side_effect=[ImportError("ddgs"), bing]):
            self.assertEqual((await chain.search_with_fallback("q", 1)).engine, "bing")
        bing.search.assert_awaited_once_with("q", 1)

    def setUp(self) -> None:
        network_guard = patch(
            "aiohttp.ClientSession",
            side_effect=AssertionError("Fallback regression tests must not issue network requests"),
        )
        network_guard.start()
        self.addCleanup(network_guard.stop)

    def make_chain(
        self,
        *,
        enabled: tuple[str, ...] = ("anysearch", "exa"),
        default: str = "anysearch",
        order: tuple[str | dict[str, str], ...] | None = None,
        exa_keys: tuple[str, ...] = ("fake-exa-key",),
    ) -> EngineChain:
        values = {f"{name}_enabled": name in enabled for name in _ENGINE_NAMES}
        values.update(
            exa_api_keys=list(exa_keys),
            tavily_api_keys=["fake-tavily-key"],
            webz_api_keys=["fake-webz-key"],
            deepseek_api_keys=["fake-deepseek-key"],
            you_api_keys=["fake-you-key"],
        )
        backend: dict[str, object] = {"default_engine": default}
        if order is not None:
            backend["engine_order"] = list(order)
        chain = EngineChain(EnginesSection(**values), SearchBackendSection.model_validate(backend))
        for name in _ENGINE_NAMES:
            getattr(chain, name).search = AsyncMock(return_value=[])
        return chain

    @staticmethod
    def spy_on_order(chain: EngineChain) -> Mock:
        calls = Mock()
        for name in _ENGINE_NAMES:
            calls.attach_mock(getattr(chain, name).search, name)
        return calls

    async def test_vertical_editor_rows_call_only_the_displayed_engines_in_their_displayed_order(self) -> None:
        order = ({"engine": "You 新闻"}, {"engine": "搜狗"}, {"engine": "Webz.io"})
        chain = self.make_chain(enabled=_ENGINE_NAMES, order=order, default="exa")
        calls = self.spy_on_order(chain)
        chain.exa.search.return_value = [_result("Should not be called")]
        results = [_result()]
        chain.webz.search.return_value = results
        self.assertEqual(await chain.search_with_fallback("query", 2), (results, "webz"))
        self.assertEqual([call[0] for call in calls.mock_calls], ["you_news", "sogou", "webz"])

    async def test_custom_order_handles_each_failure_and_stops_after_first_success(self) -> None:
        chain = self.make_chain(
            enabled=_ENGINE_NAMES, default="deepseek", order=("sogou", "bing", "tavily", "duckduckgo", "exa")
        )
        calls = self.spy_on_order(chain)
        results = [_result()]
        chain.deepseek.search.return_value = results
        chain.sogou.search.side_effect = RuntimeError("provider unavailable")
        chain.tavily.search.side_effect = TimeoutError("request expired")
        chain.duckduckgo.search.return_value = results
        self.assertEqual(await chain.search_with_fallback("query", 2), (results, "duckduckgo"))
        self.assertEqual([call[0] for call in calls.mock_calls], ["sogou", "bing", "tavily", "duckduckgo"])

    async def test_custom_order_never_appends_working_unlisted_engines(self) -> None:
        for order in ((), ("sogou", "bing")):
            with self.subTest(order=order):
                chain = self.make_chain(enabled=_ENGINE_NAMES, default="anysearch", order=order)
                calls = self.spy_on_order(chain)
                chain.anysearch.search.return_value = [_result()]
                self.assertEqual(await chain.search_with_fallback("query", 2), ([], ""))
                self.assertEqual([call[0] for call in calls.mock_calls], list(order))

    async def test_custom_order_still_skips_unavailable_engines_and_preserves_tavily_state(self) -> None:
        chain = self.make_chain(
            enabled=("exa", "tavily", "keenable"), exa_keys=(), order=("exa", "google", "tavily", "keenable")
        )
        calls = self.spy_on_order(chain)
        results = [_result()]
        summary = _result("Tavily Summary", rank=-1, url="", content="Tavily answer")
        chain.tavily.search.return_value = [summary, *results]
        first = await chain.search_with_fallback("q", 3, tavily_topic="news")
        self.assertEqual(first, ([summary, *results], "tavily"))
        self.assertEqual([call[0] for call in calls.mock_calls], ["tavily"])
        chain.tavily.search.assert_awaited_once_with("q", 3, topic="news")
        self.assertEqual(first.inline_answer, "Tavily answer")
        chain.tavily.search.return_value = []
        chain.keenable.search.return_value = results
        second = await chain.search_with_fallback("q", 2)
        self.assertEqual(second, (results, "keenable"))
        self.assertIsNone(second.inline_answer)
        self.assertEqual(first.inline_answer, "Tavily answer")

    async def test_new_default_engine_runs_first_and_success_stops_fallback(self) -> None:
        for default in ("anysearch", "exa", "keenable", "webz"):
            with self.subTest(default=default):
                chain = self.make_chain(default=default, enabled=_ENGINE_NAMES)
                results = [_result()]
                getattr(chain, default).search.return_value = results
                response = await chain.search_with_fallback("Original question", 4)
                self.assertEqual(response, (results, default))
                self.assertIsNone(response.inline_answer)
                for engine_name in _ENGINE_NAMES:
                    search = getattr(chain, engine_name).search
                    if engine_name == default:
                        search.assert_awaited_once_with("Original question", 4)
                    else:
                        search.assert_not_awaited()

    async def test_enabled_anysearch_can_run_anonymously(self) -> None:
        chain = self.make_chain(enabled=("anysearch",))
        self.assertFalse(chain.anysearch.has_api_keys())
        results = [_result()]
        chain.anysearch.search.return_value = results
        self.assertEqual(await chain.search_with_fallback("question", 3), (results, "anysearch"))
        chain.anysearch.search.assert_awaited_once_with("question", 3)

    async def test_exa_without_keys_is_skipped_and_falls_back_to_anysearch(self) -> None:
        chain = self.make_chain(default="exa", exa_keys=())
        results = [_result()]
        chain.anysearch.search.return_value = results
        self.assertEqual(await chain.search_with_fallback("question", 3), (results, "anysearch"))
        chain.exa.search.assert_not_awaited()

    async def test_disabled_new_engines_are_never_requested(self) -> None:
        chain = self.make_chain(enabled=("bing",), default="exa")
        results = [_result()]
        chain.bing.search.return_value = results
        self.assertEqual(await chain.search_with_fallback("question", 3), (results, "bing"))
        chain.anysearch.search.assert_not_awaited()
        chain.exa.search.assert_not_awaited()

    async def test_new_engines_fall_back_to_each_other_after_empty_results_or_exceptions(self) -> None:
        for default, fallback in (("anysearch", "exa"), ("exa", "anysearch")):
            for failure in ([], RuntimeError("Search unavailable")):
                with self.subTest(default=default, failure=type(failure).__name__):
                    chain = self.make_chain(default=default)
                    primary = getattr(chain, default).search
                    if isinstance(failure, Exception):
                        primary.side_effect = failure
                    else:
                        primary.return_value = failure
                    results = [_result()]
                    getattr(chain, fallback).search.return_value = results
                    self.assertEqual(await chain.search_with_fallback("question", 3), (results, fallback))
                    primary.assert_awaited_once_with("question", 3)
                    getattr(chain, fallback).search.assert_awaited_once_with("question", 3)

    async def test_new_engine_failure_still_reaches_existing_bing_fallback(self) -> None:
        chain = self.make_chain(enabled=("anysearch", "exa", "bing"))
        chain.anysearch.search.side_effect = RuntimeError("Search unavailable")
        results = [_result()]
        chain.bing.search.return_value = results
        self.assertEqual(await chain.search_with_fallback("question", 3), (results, "bing"))
        chain.anysearch.search.assert_awaited_once_with("question", 3)
        chain.exa.search.assert_awaited_once_with("question", 3)
        chain.bing.search.assert_awaited_once_with("question", 3)

    async def test_new_engine_failure_keeps_existing_api_fallback_and_tavily_topic(self) -> None:
        for fallback in ("deepseek", "tavily", "you"):
            with self.subTest(fallback=fallback):
                chain = self.make_chain(enabled=("anysearch", "exa", fallback))
                chain.anysearch.search.side_effect = RuntimeError("Search unavailable")
                results = [_result()]
                if fallback == "tavily":
                    results.insert(0, _result("Tavily Summary", rank=-1, url="", content="Tavily server answer"))
                getattr(chain, fallback).search.return_value = results
                response = await chain.search_with_fallback("question", 3, tavily_topic="general")
                self.assertEqual(response, (results, fallback))
                chain.anysearch.search.assert_awaited_once_with("question", 3)
                if fallback == "tavily":
                    chain.tavily.search.assert_awaited_once_with("question", 3, topic="general")
                    self.assertEqual(response.inline_answer, "Tavily server answer")
                else:
                    getattr(chain, fallback).search.assert_awaited_once_with("question", 3)
                    self.assertIsNone(response.inline_answer)

    async def test_all_empty_engines_preserve_the_empty_chain_contract(self) -> None:
        chain = self.make_chain()
        self.assertEqual(await chain.search_with_fallback("question", 3), ([], ""))


if __name__ == "__main__":
    unittest.main()
