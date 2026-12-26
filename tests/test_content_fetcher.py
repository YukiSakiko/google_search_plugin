import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from plugins.google_search_plugin.core.workers import WorkerPool
from plugins.google_search_plugin.pipelines import content_fetcher as content
from plugins.google_search_plugin.pipelines.llm_runner import LLMCallError
from plugins.google_search_plugin.pipelines.public_fetch import HTML_TYPES, MAX_HTML_BYTES, PublicResource
from plugins.google_search_plugin.pipelines.url_pipeline import UrlPipeline
from plugins.google_search_plugin.pipelines.zhihu_extractor import ZhihuExtractor
from plugins.google_search_plugin.search_engines.base import SearchResult


def page(text="网页正文", media="text/html"):
    return PublicResource(text.encode(), media, "utf-8")


def row(name, body=""):
    return SearchResult(name, f"https://{name}.example.org/", "摘要", "摘要", content=body)


class ContentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pool = WorkerPool(2)
        self.addCleanup(self.pool.close)
        self.backend = SimpleNamespace(proxy="", content_timeout=2, max_content_length=0, user_agents=["test-agent"])
        self.engines = SimpleNamespace(you_contents_enabled=False, you_contents_force=False)
        self.zhihu = ZhihuExtractor(zhihu_cookies="fixture")
        self.fetcher = content.ContentFetcher(
            backend_cfg=self.backend,
            engines_cfg=self.engines,
            zhihu_extractor=self.zhihu,
            you_contents=None,
            workers=self.pool,
        )
        self.addAsyncCleanup(self.fetcher.aclose)

    async def test_private_urls_cannot_reach_the_supplied_session_or_model(self):
        session = MagicMock()
        llm = SimpleNamespace(generate=AsyncMock())
        name = AsyncMock()
        pipeline = UrlPipeline(content_fetcher=self.fetcher, llm_runner=llm, resolve_bot_name=name)
        self.addAsyncCleanup(pipeline.aclose)
        for url in ("http://127.0.0.1:8000", "http://169.254.169.254/latest/meta-data/", "https://[::1]/"):
            self.assertIsNone(await self.fetcher.fetch_single(session, url))
            self.assertEqual(await pipeline.run(url), "")
        session.get.assert_not_called()
        name.assert_not_awaited()
        llm.generate.assert_not_awaited()

    async def test_public_path_uses_bounded_resource_and_worker_pool(self):
        def extract(*args):
            return threading.current_thread().name

        with (
            patch.object(content, "fetch_public_resource", AsyncMock(return_value=page())) as download,
            patch.object(self.fetcher, "_extract_page", side_effect=extract),
        ):
            result = await self.fetcher.fetch_single("https://example.org/page")
            self.assertTrue(result.startswith("gsp-worker"))
            self.assertEqual(download.await_args.kwargs["max_bytes"], MAX_HTML_BYTES)
            self.assertEqual(download.await_args.kwargs["allowed_types"], HTML_TYPES)
            self.assertEqual(download.await_args.kwargs["user_agent"], "test-agent")

    async def test_zero_means_fifty_thousand_for_public_download(self):
        with patch.object(content, "fetch_public_resource", AsyncMock(return_value=page("a" * 51000, "text/plain"))):
            self.assertEqual(len(await self.fetcher.fetch_single("https://example.org")), 50_000)

    async def test_cookies_and_cache_are_separate_from_public_excerpts(self):
        url = "https://www.zhihu.com/question/42"
        with (
            patch.object(content, "fetch_public_resource", AsyncMock(return_value=page("公开信息"))) as public,
            patch.object(self.zhihu, "fetch", AsyncMock(return_value="专用内容")) as authenticated,
        ):
            self.assertEqual(await self.fetcher.fetch_single(url), "专用内容")
            self.assertEqual(await self.fetcher.fetch_single(url + "?share=1"), "专用内容")
            self.assertEqual(await self.fetcher.fetch_public_excerpt(url), "公开信息")
            self.assertEqual(await self.fetcher.fetch_single("https://www.zhihu.com/topic/1"), "公开信息")
            self.zhihu._cookies = ""
            self.assertEqual(await self.fetcher.fetch_single(url), "公开信息")
            self.assertEqual(public.await_count, 2)
            authenticated.assert_awaited_once_with(url)

    async def test_cache_limits_parallelism_and_folds_matching_requests(self):
        active = peak = calls = 0

        async def fetch(*args, **kwargs):
            nonlocal active, peak, calls
            active += 1
            calls += 1
            peak = max(active, peak)
            await asyncio.sleep(0.01)
            active -= 1
            return page()

        with patch.object(content, "fetch_public_resource", side_effect=fetch):
            jobs = [self.fetcher.fetch_single(f"https://example.org/{i % 20}") for i in range(40)]
            self.assertEqual(await asyncio.gather(*jobs), ["网页正文"] * 40)
            self.assertEqual(calls, 20)
            self.assertGreater(peak, 1)
            self.assertLessEqual(peak, 6)

    async def test_batch_deduplicates_urls_keeps_livecrawl_and_skips_failures(self):
        rows = [row("first", "livecrawl"), row("second"), row("second"), row("broken")] + [
            row(str(i)) for i in range(10)
        ]

        async def fetch(url):
            if "broken" in url:
                raise OSError("network")
            return "新的内容"

        with patch.object(self.fetcher, "fetch_single", side_effect=fetch) as download:
            result = await self.fetcher.fetch_batch(rows, last_success_engine="you")
        self.assertIs(result, rows)
        self.assertEqual(download.await_count, 5)
        self.assertEqual(rows[0].content, "livecrawl")
        self.assertEqual(rows[1].content, "新的内容")
        self.assertEqual(rows[2].content, "新的内容")
        self.assertFalse(rows[3].content)
        self.assertFalse(rows[-1].content)
        self.assertEqual(rows[1].abstract, "摘要")

    async def test_you_contents_does_not_receive_private_destinations(self):
        self.engines.you_contents_enabled = True
        rows = [row("first"), SearchResult("private", "https://127.0.0.1/", "")]
        client = SimpleNamespace(
            has_api_keys=lambda: True, fetch_contents=AsyncMock(return_value={rows[0].url: "y" * 55_000})
        )
        self.fetcher._you_contents = client
        with patch.object(content, "is_public_destination", side_effect=[True, False]):
            await self.fetcher.fetch_batch(rows, last_success_engine="you")
        client.fetch_contents.assert_awaited_once_with([rows[0].url])
        self.assertEqual(len(rows[0].content), 50_000)
        self.assertEqual(rows[1].content, "")

    async def test_batch_cancels_and_joins_tail_after_usable_pages(self):
        rows = [row(str(i)) for i in range(4)]
        cancelled = asyncio.Event()

        async def fetch(url):
            if url == rows[-1].url:
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            return "正文"

        with (
            patch.object(self.fetcher, "fetch_single", side_effect=fetch),
            patch.object(content, "_SOFT_TIMEOUT", 0.02),
        ):
            await asyncio.wait_for(self.fetcher.fetch_batch(rows, last_success_engine="google"), 1)
        self.assertEqual([r.content for r in rows], ["正文", "正文", "正文", ""])
        self.assertTrue(cancelled.is_set())

    async def test_failed_pages_do_not_poison_cache(self):
        with patch.object(content, "fetch_public_resource", side_effect=[ValueError("invalid"), page()]):
            self.assertIsNone(await self.fetcher.fetch_single("https://example.org/"))
            self.assertEqual(await self.fetcher.fetch_single("https://example.org/"), "网页正文")


class UrlPipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.name = AsyncMock(return_value="小麦")
        self.fetcher = SimpleNamespace(fetch_single=AsyncMock(return_value="网页正文"))
        self.llm = SimpleNamespace(generate=AsyncMock(return_value="总结"))
        self.pipeline = UrlPipeline(content_fetcher=self.fetcher, llm_runner=self.llm, resolve_bot_name=self.name)
        self.addAsyncCleanup(self.pipeline.aclose)

    async def test_fetch_and_summary_singleflight_and_global_invalidation(self):
        url = "https://example.org/path?private_signature=test-secret#fragment"
        responses = await asyncio.gather(*(self.pipeline.run(url) for _ in range(20)))
        self.assertEqual(responses, ["总结"] * 20)
        self.fetcher.fetch_single.assert_awaited_once_with(url)
        self.name.assert_awaited_once()
        self.llm.generate.assert_awaited_once()
        prompt = self.llm.generate.await_args.args[0]
        self.assertIn("小麦", prompt)
        self.assertIn("https://example.org/path", prompt)
        self.assertNotIn("test-secret", prompt)
        self.assertEqual(await self.pipeline.run(url), "总结")
        self.assertEqual(self.llm.generate.await_count, 1)
        self.pipeline.clear_cache()
        await self.pipeline.run(url)
        await self.pipeline.run(url, bot_name="另一个昵称")
        self.assertEqual(self.name.await_count, 2)
        self.assertEqual(self.llm.generate.await_count, 3)

    async def test_empty_or_failed_llm_does_not_echo_or_cache_page(self):
        self.llm.generate.side_effect = ["   ", LLMCallError("private"), "恢复"]
        for _ in range(2):
            result = await self.pipeline.run("https://example.org/")
            self.assertIn("暂时不可用", result)
            self.assertNotIn("网页正文", result)
            self.assertNotIn("private", result)
        self.assertEqual(await self.pipeline.run("https://example.org/"), "恢复")
