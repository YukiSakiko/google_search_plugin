from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import asyncio
import base64
import unittest

from plugins.google_search_plugin.config import ReverseImageSection, SearchBackendSection
from plugins.google_search_plugin.core import cache
from plugins.google_search_plugin.pipelines import reverse_image_pipeline as reverse
from plugins.google_search_plugin.search_engines.reverse_image import ReverseImageMatch, ReverseImageOutput

B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
PNG = base64.b64decode(B64)


class ReverseCacheTests(unittest.IsolatedAsyncioTestCase):
    def test_large_decode_rejects_internal_padding(self):
        decoded = base64.b64decode("ABCD" * (32768 + 8))
        self.assertEqual(reverse._decode_image(base64.b64encode(decoded).decode()), decoded)
        invalid = "ABCD" * (32768 - 1) + "AQ==AAAA"
        with self.assertRaisesRegex(ValueError, "图片数据无效"):
            reverse._decode_image(invalid)

    async def test_no_hash_combines_decode_digest_and_thumbnail_in_one_worker(self):
        pipe = self.pipeline()
        with (
            patch.object(reverse, "run_worker", wraps=reverse.run_worker) as run,
            patch.object(reverse, "prepare_upload", return_value=b"thumbnail") as prepare,
        ):
            await pipe.run_from_base64(B64)
        run.assert_awaited_once()
        prepare.assert_called_once_with(PNG)
        pipe.search_raw.assert_awaited_once_with(image_bytes=b"thumbnail", image_url="")
        self.assertIsNotNone(pipe._image_cache.get("image:" + reverse.compute_image_hash(PNG)))
        self.assertIsNone(pipe._image_cache.get("image:" + reverse.compute_image_hash(b"thumbnail")))

    def pipeline(self, **kwargs):
        pipe = reverse.ReverseImagePipeline(reverse_cfg=ReverseImageSection(**kwargs), backend_cfg=SearchBackendSection())
        pipe.search_raw = AsyncMock(return_value=ReverseImageOutput(engine="yandex", tags=["ok"]))
        pipe.download_image_url = AsyncMock(return_value=reverse.PublicResource(PNG, "image/png", None))
        self.addAsyncCleanup(pipe.aclose)
        return pipe

    async def test_visual_search_sessions_use_the_first_configured_user_agent(self):
        pipe = self.pipeline(google_lens_enabled=False)
        pipe._backend.user_agents = ["primary", "secondary"]
        with patch.object(reverse.random, "choice", return_value="secondary"):
            for engine in (pipe.bing, pipe.yandex):
                self.assertEqual(engine._headers["User-Agent"], "primary")

    async def test_hash_hit_and_ten_parallel_subscribers_require_one_decode(self):
        pipe = self.pipeline()
        with patch.object(reverse, "_decode_image", wraps=reverse._decode_image) as decode:
            replies = await asyncio.gather(*(pipe.run_from_base64(B64, "some-hash") for _ in range(10)))
            self.assertEqual(len(set(replies)), 1)
            self.assertEqual(pipe.get_cached_image("some-hash"), replies[0])
            self.assertEqual(await pipe.run_from_base64("invalid", "some-hash"), replies[0])
            decode.assert_called_once()
        pipe.search_raw.assert_awaited_once()

    async def test_url_download_singleflight_and_separate_alias_capacity(self):
        pipe = self.pipeline()
        url = "https://example.org/image?signature=test"
        replies = await asyncio.gather(*(pipe.run(image_url=url) for _ in range(10)))
        self.assertEqual(len(set(replies)), 1)
        pipe.download_image_url.assert_awaited_once()
        pipe.search_raw.assert_awaited_once()
        self.assertEqual(len(pipe._url_alias_cache), 1)
        self.assertEqual(len(pipe._image_cache), 1)
        pipe.clear_cache()
        self.assertEqual(len(pipe._url_alias_cache) + len(pipe._image_cache), 0)

    async def test_outcomes_keep_engine_and_cache_status_without_shared_state(self):
        pipe = self.pipeline(google_lens_enabled=False)
        first_url = "https://example.org/plain"
        second_url = "https://example.org/other"
        pipe.download_image_url.side_effect = lambda url, previous: reverse.PublicResource(
            PNG + url.encode(), "image/png", None,
        )

        async def search(image_bytes, image_url):
            self.assertFalse(image_bytes)
            await asyncio.sleep(0)
            engine = "bing" if image_url == first_url else "yandex"
            return ReverseImageOutput(engine=engine, ai_overview=engine)

        pipe.search_raw.side_effect = search
        with patch.object(reverse, "prepare_upload", side_effect=AssertionError("公网链接无需缩图")):
            first, second = await asyncio.gather(*(pipe.run_outcome(image_url=url) for url in (first_url, second_url)))
            repeat = await pipe.run_outcome(image_url=first_url)
        self.assertEqual((first.engine, second.engine, repeat.engine), ("bing", "yandex", "bing"))
        self.assertFalse(first.from_cache or second.from_cache)
        self.assertTrue(repeat.from_cache)
        self.assertEqual(first.text, repeat.text)

    async def test_no_engines_or_invalid_base64_rejected_before_search(self):
        pipe = self.pipeline(google_lens_enabled=False, yandex_enabled=False, bing_enabled=False)
        with self.assertRaisesRegex(ValueError, "没有启用"):
            await pipe.run(image_url="https://example.org/image")
        pipe.download_image_url.assert_not_awaited()
        pipe = self.pipeline()
        for image in ("", "##invalid##", B64[:20]):
            with self.assertRaises(ValueError):
                await pipe.run_from_base64(image, "x")
        pipe.search_raw.assert_not_awaited()
        self.assertIsNone(pipe.get_cached_image("x"))

    async def test_host_namespaces_cannot_overlap_or_poison_byte_cache(self):
        pipe = self.pipeline()
        await pipe.run_from_base64(B64, reverse.compute_image_hash(PNG))
        await pipe.run(image_bytes=PNG)
        self.assertEqual(pipe.search_raw.await_count, 2)

    async def test_links_only_retry_after_one_minute_then_back_off(self):
        pipe = self.pipeline()
        pipe.search_raw.return_value = ReverseImageOutput(
            engine="google_lens", matches=[ReverseImageMatch("Result", "https://example.org")]
        )
        clock = SimpleNamespace(monotonic=MagicMock(return_value=0))
        with patch.object(cache, "time", clock):
            for offset, expected in ((0, 1), (15, 1), (59, 1), (60, 2), (179, 2), (180, 3)):
                clock.monotonic.return_value = offset
                await pipe.run_from_base64(B64, "sample")
                self.assertEqual(pipe.search_raw.await_count, expected)

    async def test_revalidates_alias_then_refreshes_different_content_at_same_url(self):
        pipe = self.pipeline()
        del pipe.download_image_url
        pipe._backend.user_agents = ["media-test"]
        url = "https://example.org/same-image"
        modified = "Wed, 21 Oct 2015 07:28:00 GMT"
        resources = [
            reverse.PublicResource(PNG, "image/png", None, '"v1"', modified, cache_control="no-cache"),
            reverse.PublicResource(b"", "", None, not_modified=True),
            reverse.PublicResource(PNG + b"new", "image/png", None, '"v2"', cache_control="max-age=30"),
        ]
        pipe.search_raw.side_effect = [
            ReverseImageOutput(engine="bing", tags=["original"]),
            ReverseImageOutput(engine="bing", tags=["modified"]),
        ]
        with patch.object(reverse, "fetch_public_resource", side_effect=resources) as fetch:
            original = await pipe.run(image_url=url)
            self.assertEqual(await pipe.run(image_url=url), original)
            pipe.search_raw.assert_awaited_once()
            updated = await pipe.run(image_url=url)
            self.assertIn("modified", updated)
            self.assertEqual(await pipe.run(image_url=url), updated)
        self.assertEqual(fetch.await_count, 3)
        for call in fetch.await_args_list[1:]:
            self.assertEqual(call.kwargs["user_agent"], "media-test")
            self.assertEqual(call.kwargs["etag"], '"v1"')
            self.assertEqual(call.kwargs["last_modified"], modified)

    async def test_no_store_never_reuses_url_or_validator(self):
        pipe = self.pipeline()
        pipe.download_image_url.return_value = reverse.PublicResource(
            PNG, "image/png", None, '"private"', cache_control="private, no-store",
        )
        for _ in range(2):
            await pipe.run(image_url="https://example.org/volatile")
        self.assertFalse(pipe._url_alias_cache)
        self.assertEqual(pipe.download_image_url.await_count, 2)
        pipe.search_raw.assert_awaited_once()

    async def test_failure_does_not_fill_result_or_alias_and_can_be_retried(self):
        pipe = self.pipeline()
        pipe.search_raw.side_effect = [
            ReverseImageOutput(engine="", error="服务暂不可用"),
            ReverseImageOutput(engine="bing", ai_overview="result"),
        ]
        with self.assertRaisesRegex(ValueError, "服务暂不可用"):
            await pipe.run(image_url="https://example.org/photo")
        self.assertFalse(pipe._url_alias_cache)
        self.assertFalse(pipe._image_cache)
        self.assertIn("result", await pipe.run(image_url="https://example.org/photo"))

    async def test_unload_cancels_loader_and_clears_caches(self):
        pipe = self.pipeline()
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def hang(**kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        pipe.search_raw = hang
        task = asyncio.create_task(pipe.run_from_base64(B64, "test"))
        await asyncio.wait_for(started.wait(), 1)
        await pipe.aclose()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        self.assertTrue(cancelled.is_set())
        self.assertFalse(pipe._image_cache)
