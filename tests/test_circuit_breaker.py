"""验证顺序降级、整链时限及并发半开探测。"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
import asyncio
import unittest

from provider_http import response_context, session_context

from plugins.google_search_plugin.config import EnginesSection, SearchBackendSection
from plugins.google_search_plugin.pipelines.engine_chain import EngineChain, SearchResponse, search_time_budget
from plugins.google_search_plugin.search_engines.base import SearchResult
from plugins.google_search_plugin.search_engines.registry import EngineSpec

_CLOCK = "plugins.google_search_plugin.pipelines.engine_chain.monotonic"
_DELAY = "plugins.google_search_plugin.pipelines.engine_chain._HEDGE_DELAY"
_HITS = [SearchResult("result", "https://example.com", "body")]


def _make_chain() -> EngineChain:
    backend = SearchBackendSection(engine_order=["anysearch", "bing"])
    chain = EngineChain(EnginesSection(anysearch_enabled=True, bing_enabled=True), backend)
    chain.bing.search = AsyncMock(return_value=_HITS)
    return chain


class CircuitBreakerTests(unittest.IsolatedAsyncioTestCase):
    async def test_exhausted_credentials_skip_the_whole_engine_until_the_earliest_retry(self):
        backend = SearchBackendSection(engine_order=["anysearch", "bing"])
        chain = EngineChain(EnginesSection(anysearch_api_keys=["first", "second"]), backend)
        chain.bing.search = AsyncMock(return_value=_HITS)
        context, session = session_context(
            response_context(status=401),
            response_context(status=429, headers={"Retry-After": "17"}),
            response_context({"code": 0, "data": {"results": [{"title": "ok", "url": "https://example.org/"}]}}),
        )
        with (
            patch(_CLOCK, return_value=100) as clock,
            patch("plugins.google_search_plugin.search_engines.api_base.time") as api_clock,
            patch("aiohttp.ClientSession", return_value=context),
            patch.object(chain.anysearch, "search", wraps=chain.anysearch.search) as search,
        ):
            api_clock.monotonic.return_value = 100
            self.assertEqual((await chain.search_with_fallback("first", 1)).engine, "bing")
            clock.return_value = 116.9
            self.assertEqual((await chain.search_with_fallback("next", 1)).engine, "bing")
            search.assert_awaited_once()
            clock.return_value = api_clock.monotonic.return_value = 117
            self.assertEqual((await chain.search_with_fallback("after", 1)).engine, "anysearch")
        self.assertEqual(session.post.call_count, 3)
        headers = [call.kwargs["headers"]["Authorization"] for call in session.post.call_args_list]
        self.assertEqual(headers[1], headers[2])

    async def test_google_challenge_skips_engine_for_300_seconds_then_allows_a_single_probe(self):
        backend = SearchBackendSection(engine_order=["google", "bing"])
        chain = EngineChain(EnginesSection(google_enabled=True), backend)
        chain.bing.search = AsyncMock(return_value=_HITS)
        challenge = (302, "https://sorry.google.com/sorry/index", "")
        started, release = asyncio.Event(), asyncio.Event()

        async def recover(*_args):
            started.set()
            await release.wait()
            return _HITS

        with (
            patch(_CLOCK, return_value=20) as clock,
            patch("plugins.google_search_plugin.search_engines.google.time") as google_clock,
            patch.object(chain.google, "_fetch", return_value=challenge) as fetch,
        ):
            google_clock.monotonic.return_value = 20
            self.assertEqual((await chain.search_with_fallback("first", 1)).engine, "bing")
            fetch.assert_awaited_once()
            chain.google.search = AsyncMock(side_effect=recover)
            clock.return_value = 319.9
            self.assertEqual((await chain.search_with_fallback("next", 1)).engine, "bing")
            chain.google.search.assert_not_awaited()
            clock.return_value = 320
            probe = asyncio.create_task(chain.search_with_fallback("probe", 1))
            try:
                await asyncio.wait_for(started.wait(), 1)
                self.assertEqual((await chain.search_with_fallback("other", 1)).engine, "bing")
                chain.google.search.assert_awaited_once()
            finally:
                release.set()
            self.assertEqual((await probe).engine, "google")
            self.assertEqual((await chain.search_with_fallback("after", 1)).engine, "google")

    async def test_opt_in_hedge_waits_two_seconds_and_joins_slow_primary(self) -> None:
        backend = SearchBackendSection(engine_order=["bing", "sogou"], parallel_fallback=True)
        chain = EngineChain(EnginesSection(), backend)
        cancelled = asyncio.Event()

        async def blocked(*_args):
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        chain.bing.search = AsyncMock(side_effect=blocked)
        chain.sogou.search = AsyncMock(return_value=_HITS)
        started = asyncio.get_running_loop().time()
        result = await asyncio.wait_for(chain.search_with_fallback("test", 1), 5)
        self.assertGreaterEqual(asyncio.get_running_loop().time() - started, 1.99)
        self.assertEqual(result.engine, "sogou")
        self.assertTrue(cancelled.is_set())
        self.assertEqual(chain._circuits["bing"].failures, 0)
        chain.bing.search.assert_awaited_once()
        chain.sogou.search.assert_awaited_once()

    async def test_paid_and_anonymous_api_engines_and_default_settings_remain_sequential(self) -> None:
        settings = EnginesSection(exa_enabled=True, exa_api_keys=["key"], keenable_enabled=True)
        for first, next_name, enabled in (
            ("bing", "sogou", False),
            ("bing", "exa", True),
            ("exa", "bing", True),
            ("bing", "anysearch", True),
            ("keenable", "bing", True),
        ):
            with self.subTest(first=first, second=next_name), patch(_DELAY, 0.001):
                backend = SearchBackendSection(engine_order=[first, next_name], parallel_fallback=enabled)
                chain = EngineChain(settings, backend)

                async def primary(*_args):
                    await asyncio.sleep(0.02)
                    return _HITS

                chain.get_engine(first).search = primary
                backup = chain.get_engine(next_name)
                backup.search = AsyncMock(return_value=_HITS)
                self.assertEqual((await chain.search_with_fallback("test", 1)).engine, first)
                backup.search.assert_not_awaited()

    async def test_empty_hedge_preserves_primary_and_cancellation_joins_both_requests(self) -> None:
        backend = SearchBackendSection(engine_order=["bing", "sogou"], parallel_fallback=True)
        chain = EngineChain(EnginesSection(), backend)
        started, release = asyncio.Event(), asyncio.Event()
        finished = []

        async def primary(*_args):
            try:
                await release.wait()
                return _HITS
            finally:
                finished.append("primary")

        async def secondary(*_args):
            started.set()
            try:
                await asyncio.Future()
            finally:
                finished.append("secondary")

        chain.bing.search = primary
        chain.sogou.search = secondary
        with patch(_DELAY, 0.01):
            task = asyncio.create_task(chain.search_with_fallback("first", 1))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertCountEqual(finished, ["primary", "secondary"])
            chain.sogou.search = AsyncMock(return_value=[])
            task = asyncio.create_task(chain.search_with_fallback("second", 1))
            await asyncio.sleep(0.05)
            release.set()
            self.assertEqual((await task).engine, "bing")
            chain.sogou.search.assert_awaited_once()

    async def test_deepseek_model_deadline_does_not_consume_the_other_engines_budget(self) -> None:
        settings = EnginesSection(deepseek_enabled=True, deepseek_api_keys=["key"])
        backend = SearchBackendSection(engine_order=["deepseek", "bing"], timeout=1)
        for llm_timeout, expected in ((1, 45), (120, 120)):
            self.assertEqual(search_time_budget(settings, backend, llm_timeout), 2 + expected)
            self.assertEqual(EngineChain(settings, backend, llm_timeout_seconds=llm_timeout).deepseek.TIMEOUT, expected)
        self.assertEqual(search_time_budget(EnginesSection(deepseek_enabled=True), backend), 2)
        self.assertEqual(search_time_budget(settings, SearchBackendSection(engine_order=["bing"], timeout=1)), 2)
        short = backend.model_copy(update={"timeout": 0.05})
        chain = EngineChain(settings, short)

        async def delayed_failure(*_args):
            await asyncio.sleep(0.15)
            raise OSError()

        chain.deepseek.search = AsyncMock(side_effect=delayed_failure)
        chain.bing.search = AsyncMock(return_value=_HITS)
        self.assertEqual((await chain.search_with_fallback("query", 1)).engine, "bing")
        chain.bing.search.assert_awaited_once()
        self.assertEqual(chain._circuits["deepseek"].failures, 1)

    async def test_unavailable_optional_engine_is_disabled_only_in_its_registry(self) -> None:
        chain = _make_chain()
        with (
            patch.object(EngineSpec, "create", side_effect=ImportError("private-detail")) as create,
            self.assertLogs("plugins.google_search_plugin", level="WARNING") as logs,
        ):
            for _ in range(2):
                self.assertIsNone(chain.get_optional_engine("you_contents"))
                self.assertIsNone(chain.get_optional_engine("anysearch"))
            self.assertEqual(create.call_count, 2)
            self.assertEqual((await chain.search_with_fallback("q", 1)).engine, "bing")
        self.assertNotIn("private-detail", "".join(logs.output))
        self.assertIsNotNone(_make_chain().get_optional_engine("anysearch"))

    def test_delivery_mode_preserves_tuple_compatibility(self) -> None:
        for name, mode in (
            ("deepseek", "direct_answer"),
            ("exa", "direct"),
            ("webz", "direct"),
            ("keenable", "direct"),
            ("anysearch", "direct"),
            ("tavily", "summarize"),
            ("bing", "summarize"),
        ):
            response = SearchResponse(_HITS, name)
            rows, provider = response
            self.assertEqual((rows, provider), (_HITS, name))
            self.assertEqual(response.delivery_mode, mode)

    async def test_consecutive_service_failures_back_off_and_recover_after_a_probe(self) -> None:
        chain = _make_chain()
        chain.anysearch.search = AsyncMock(side_effect=[OSError(), OSError(), TimeoutError(), OSError(), _HITS, _HITS])
        with patch(_CLOCK, return_value=10) as clock:
            for _ in range(2):
                self.assertEqual((await chain.search_with_fallback("q", 1)).engine, "bing")
            for attempt, retry_at in enumerate((70, 190, 490), start=2):
                clock.return_value = retry_at - 0.1
                self.assertEqual((await chain.search_with_fallback("q", 1)).engine, "bing")
                self.assertEqual(chain.anysearch.search.await_count, attempt)
                clock.return_value = retry_at
                result = await chain.search_with_fallback("q", 1)
                self.assertEqual(result.engine, "anysearch" if attempt == 4 else "bing")
            self.assertEqual((await chain.search_with_fallback("q", 1)).engine, "anysearch")
        self.assertEqual(chain.anysearch.search.await_count, 6)

    async def test_http_503_opens_the_circuit_but_an_empty_success_does_not(self) -> None:
        chain = _make_chain()
        replies = [
            response_context(status=503),
            response_context({"code": 0, "data": {"results": []}}),
            response_context({"code": 0, "data": {"results": []}}),
            response_context(status=503),
            response_context(status=503),
        ]
        context, session = session_context(*replies)
        with patch("aiohttp.ClientSession", return_value=context):
            for i in range(6):
                self.assertEqual((await chain.search_with_fallback(str(i), 1)).engine, "bing")
        self.assertEqual(session.post.call_count, 5)

    async def test_only_one_probe_runs_and_cancellation_releases_it(self) -> None:
        chain = _make_chain()
        entered = asyncio.Event()

        async def block(*_):
            entered.set()
            await asyncio.Future()

        chain.anysearch.search = AsyncMock(side_effect=OSError())
        with patch(_CLOCK, return_value=1) as clock:
            await chain.search_with_fallback("first", 1)
            await chain.search_with_fallback("second", 1)
            clock.return_value = 100
            chain.anysearch.search = AsyncMock(side_effect=block)
            probe = asyncio.create_task(chain.search_with_fallback("probe", 1))
            await asyncio.wait_for(entered.wait(), 1)
            try:
                other = await asyncio.wait_for(chain.search_with_fallback("other", 1), 1)
                self.assertEqual(other.engine, "bing")
                chain.anysearch.search.assert_awaited_once()
            finally:
                probe.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await probe
            chain.anysearch.search = AsyncMock(return_value=_HITS)
            self.assertEqual((await chain.search_with_fallback("after", 1)).engine, "anysearch")

    async def test_old_inflight_success_does_not_clear_a_new_cooldown(self) -> None:
        chain = _make_chain()
        entered, release = asyncio.Event(), asyncio.Event()

        async def search(query, _count):
            if query == "old":
                entered.set()
                await release.wait()
                return _HITS
            raise TimeoutError("transient failure")

        chain.anysearch.search = AsyncMock(side_effect=search)
        old = asyncio.create_task(chain.search_with_fallback("old", 1))
        await asyncio.wait_for(entered.wait(), 1)
        for _ in range(2):
            await chain.search_with_fallback("new", 1)
        release.set()
        self.assertEqual((await old).engine, "anysearch")
        self.assertEqual((await chain.search_with_fallback("another", 1)).engine, "bing")
        self.assertEqual(chain.anysearch.search.await_count, 3)

    async def test_total_budget_stops_the_chain_without_parallel_requests(self) -> None:
        backend = SearchBackendSection(engine_order=["anysearch", "bing", "sogou"], timeout=1)
        # 缩短运行时预算，避免测试真的等待两秒。
        backend = backend.model_copy(update={"timeout": 0.1})
        chain = EngineChain(EnginesSection(anysearch_enabled=True), backend)
        calls = []

        async def stall(engine):
            calls.append(("start", engine))
            try:
                await asyncio.Future()
            finally:
                calls.append(("finish", engine))

        chain.sogou.search = AsyncMock(return_value=_HITS)

        async def first(*_):
            await stall("anysearch")

        async def second(*_):
            await stall("bing")

        chain.anysearch.search = first
        chain.bing.search = second
        self.assertEqual(await asyncio.wait_for(chain.search_with_fallback("q", 1), 1), ([], ""))
        self.assertEqual(
            calls, [("start", "anysearch"), ("finish", "anysearch"), ("start", "bing"), ("finish", "bing")]
        )
        chain.sogou.search.assert_not_awaited()
        self.assertEqual(chain._circuits["anysearch"].failures, 1)
        self.assertEqual(chain._circuits["bing"].failures, 0)
