import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from plugins.google_search_plugin.config import ReverseImageSection, SearchBackendSection
from plugins.google_search_plugin.pipelines import reverse_image_pipeline as reverse
from plugins.google_search_plugin.search_engines.reverse_image import ReverseImageMatch, ReverseImageOutput


class ReverseBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_engine_construction_is_lazy_and_failure_is_isolated(self):
        pipe = reverse.ReverseImagePipeline(reverse_cfg=ReverseImageSection(), backend_cfg=SearchBackendSection())
        self.addAsyncCleanup(pipe.aclose)
        self.assertTrue(set(vars(pipe)).isdisjoint({"google_lens", "yandex", "bing", "_profiles"}))
        pipe.yandex.search = AsyncMock(return_value=ReverseImageOutput(engine="yandex", matches=[
            ReverseImageMatch(str(n), f"https://example.org/{n}") for n in range(3)
        ]))
        with patch.object(pipe, "get_lens", side_effect=ImportError("login secret")) as lens:
            with self.assertLogs(level="WARNING") as logs:
                for _ in range(2):
                    result = await pipe.search_raw(image_bytes=b"sample")
                    self.assertEqual(result.engine, "yandex")
            self.assertNotIn("login secret", str(logs.output))
            lens.assert_awaited_once()
        await pipe.aclose()
        self.assertNotIn("bing", vars(pipe))
        self.assertNotIn("google_lens", vars(pipe))

    def test_registered_budget_includes_enabled_stages(self):
        backend = SearchBackendSection(timeout=40, content_timeout=12)
        cfg = ReverseImageSection(fetch_content=True)
        total = reverse.reverse_rpc_budget(cfg, backend)
        self.assertEqual(total, 60)
        self.assertEqual(reverse._stage_limits(0), reverse._stage_limits(20))
        cfg.google_lens_enabled = False
        self.assertLess(reverse.reverse_rpc_budget(cfg, backend), total)
        cfg.yandex_enabled = False
        self.assertLess(reverse.reverse_rpc_budget(cfg, backend), 30)
        self.assertEqual(reverse._stage_limits(40)[2], 10)

    async def test_public_link_avoids_upload_but_signed_link_is_kept_private(self):
        pipe = reverse.ReverseImagePipeline(
            reverse_cfg=ReverseImageSection(google_lens_enabled=False),
            backend_cfg=SearchBackendSection(),
        )
        pipe.yandex.search = AsyncMock(return_value=ReverseImageOutput(engine="yandex"))
        pipe.bing.search = AsyncMock(return_value=ReverseImageOutput(engine="bing"))
        plain = "https://example.org/sample.jpg"
        await pipe.search_raw(image_bytes=b"data", image_url=plain)
        pipe.yandex.search.assert_awaited_once_with(image_bytes=None, image_url=plain, max_results=8)
        pipe.bing.search.assert_awaited_once_with(image_bytes=None, image_url=plain, max_results=8)
        await pipe.search_raw(image_bytes=b"data", image_url=plain + "?signature=secret")
        for engine in (pipe.yandex, pipe.bing):
            engine.search.assert_awaited_with(image_bytes=b"data", image_url="", max_results=8)
        await pipe.aclose()

    async def test_useful_result_never_uploads_to_additional_providers(self):
        pipe = reverse.ReverseImagePipeline(
            reverse_cfg=ReverseImageSection(google_lens_enabled=False, max_results=1),
            backend_cfg=SearchBackendSection(),
        )
        match = ReverseImageMatch("First", "https://example.org")
        pipe.yandex.search = AsyncMock(return_value=ReverseImageOutput(engine="yandex", matches=[match]))
        pipe.bing.search = AsyncMock()
        result = await pipe.search_raw(image_bytes=b"data")
        self.assertEqual(result.matches, [match])
        pipe.bing.search.assert_not_awaited()
        await pipe.aclose()

    async def test_bounded_search_cleans_failed_loader(self):
        pipe = reverse.ReverseImagePipeline(reverse_cfg=ReverseImageSection(), backend_cfg=SearchBackendSection())
        pipe._budget = 2.05

        async def hang(url, previous=None):
            await asyncio.Future()

        pipe.download_image_url = hang
        with self.assertRaisesRegex(ValueError, "超时"):
            await pipe.run(image_url="https://example.org/image")
        self.assertFalse(pipe._url_flights._inflight)
        await pipe.aclose()

    async def test_slow_lens_leaves_time_for_fallback(self):
        pipeline = reverse.ReverseImagePipeline(reverse_cfg=ReverseImageSection(), backend_cfg=SearchBackendSection())
        started = asyncio.Event()

        async def slow(**kwargs):
            started.set()
            await asyncio.Future()

        pipeline.google_lens.search = slow
        pipeline.bing.search = AsyncMock(return_value=ReverseImageOutput(engine="bing"))
        pipeline.yandex.search = AsyncMock(
            return_value=ReverseImageOutput(
                engine="yandex", matches=[ReverseImageMatch(title="match", url="https://example.org")]
            )
        )
        with patch.object(reverse, "_stage_limits", return_value=(0, 2, 2)):
            result = await pipeline.search_raw(image_bytes=b"fixture")
        self.assertTrue(started.is_set())
        self.assertEqual(result.engine, "yandex")
        pipeline.yandex.search.assert_awaited_once()
