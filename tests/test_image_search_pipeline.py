from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit
import asyncio
import base64
import unittest

from provider_http import response_context, session_context

from plugins.google_search_plugin.config import GoogleSearchPluginConfig
from plugins.google_search_plugin.pipelines import image_search_pipeline as media
from plugins.google_search_plugin.pipelines.public_fetch import PublicResource

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC")
IMAGE = PublicResource(PNG, "application/octet-stream", None)


def engine(*links):
    return SimpleNamespace(search_images=AsyncMock(return_value=[{"image": "https://example.org/" + u} for u in links]))


class ImageSearchTests(unittest.IsolatedAsyncioTestCase):
    def build(self, **engines):
        cfg = GoogleSearchPluginConfig()
        for name in media._IMAGE_ENGINES:
            setattr(cfg.engines, f"{name}_enabled", name in engines)
        pipeline = media.ImageSearchPipeline(
            engines_cfg=cfg.engines,
            backend_cfg=cfg.search_backend,
            engine_chain=SimpleNamespace(get_optional_engine=engines.__getitem__),
        )
        self.addAsyncCleanup(pipeline.aclose)
        return pipeline

    async def test_candidates_are_shared_but_parallel_calls_get_distinct_images(self):
        bing = engine("a", "b", "c")
        pipeline = self.build(bing=bing)
        with patch.object(media, "fetch_public_resource", return_value=IMAGE) as fetch:
            results = await asyncio.gather(*(pipeline.find_unique_image_media("cat") for _ in range(3)))
            self.assertEqual(len({result[2] for result in results}), 3)
            self.assertTrue(all(result[0] == "ok" and result[3] == "image/png" for result in results))
            self.assertTrue(all(call.kwargs["image_only"] for call in fetch.await_args_list))
            self.assertEqual((await pipeline.find_unique_image("cat")).status, "no_unique")
        bing.search_images.assert_awaited_once()

    async def test_slow_candidates_do_not_block_the_next_one_and_are_cancelled(self):
        pipeline = self.build(bing=engine("a", "b", "c", "winner"))
        cancelled = set()

        async def get(url, **kwargs):
            if url.endswith("winner"):
                await asyncio.sleep(0.1)
                return IMAGE
            try:
                await asyncio.Future()
            finally:
                cancelled.add(url)

        with patch.object(media.random, "shuffle"), patch.object(media, "fetch_public_resource", side_effect=get):
            status, data, url, mime = await asyncio.wait_for(pipeline.find_unique_image_media("cat"), 1)
        self.assertEqual((status, url, mime), ("ok", "https://example.org/winner", "image/png"))
        self.assertEqual(base64.b64decode(data), PNG)
        self.assertEqual(len(cancelled), 3)

    async def test_fallback_skips_failed_and_already_returned_candidates(self):
        pipeline = self.build(bing=engine("broken"), sogou=engine("a"), duckduckgo=engine("b"))

        async def get(url, **kwargs):
            if url.endswith("broken"):
                raise ValueError("gone")
            return IMAGE

        with patch.object(media, "fetch_public_resource", side_effect=get):
            first = await pipeline.find_unique_image("cat")
            second = await pipeline.find_unique_image("cat")
            self.assertEqual((first.url, first.engine), ("https://example.org/a", "sogou"))
            self.assertEqual((second.url, second.engine), ("https://example.org/b", "duckduckgo"))

    async def test_small_web_result_count_still_leaves_alternative_images(self):
        bing = engine("bad1", "bad2", "bad3", "usable")
        pipeline = self.build(bing=bing)
        pipeline._backend.max_results = 1

        async def get(url, **kwargs):
            if "bad" in url:
                raise OSError("gone")
            return IMAGE

        with patch.object(media.random, "shuffle"), patch.object(media, "fetch_public_resource", side_effect=get):
            result = await pipeline.find_unique_image_media("test")
        self.assertEqual(result[2], "https://example.org/usable")
        bing.search_images.assert_awaited_once_with("test", 8)

    async def test_real_engines_keep_image_candidates_separate_from_web_limit(self):
        cfg = GoogleSearchPluginConfig()
        cfg.search_backend.max_results = 1
        cfg.engines.you_images_enabled = True
        cfg.engines.you_api_keys = ["fixture"]
        pipeline = media.ImageSearchPipeline(engines_cfg=cfg.engines, backend_cfg=cfg.search_backend)
        self.addAsyncCleanup(pipeline.aclose)
        urls = [f"https://example.org/{i}.jpg" for i in range(10)]
        bing = "".join(f"""<a class="iusc" m='{{"murl":"{url}"}}'></a>""" for url in urls)
        pages = "".join(f'<li class="b_algo"><h2><a href="{url}">test page</a></h2></li>' for url in urls)
        sogou = {"success": True, "items": [{"pic_url": url} for url in urls]}
        you = {"images": {"results": [{"image_url": url} for url in urls]}}
        responses = [
            response_context(raw=bing),
            response_context(sogou),
            response_context(you),
            response_context(raw=pages),
        ]
        for response in responses:
            response.__aenter__.return_value.charset = "utf-8"
        context, session = session_context(*responses)
        with (
            patch("aiohttp.ClientSession", return_value=context),
            patch(
                "plugins.google_search_plugin.search_engines.duckduckgo._ddgs_search",
                return_value=[{"image": url} for url in urls],
            ) as ddgs,
        ):
            for name in ("bing", "sogou", "you_images", "duckduckgo"):
                with self.subTest(engine=name):
                    self.assertEqual(await pipeline._load_candidates(name, "test"), tuple(urls[:8]))
            web = await pipeline._chain.get_engine("bing").search("test", 10)
        self.assertEqual([item.url for item in web], urls[:1])
        self.assertEqual(parse_qs(urlsplit(session.get.call_args_list[0].args[0]).query)["count"], ["8"])
        self.assertEqual(ddgs.call_args.kwargs["params"]["max_results"], 8)

    async def test_no_empty_history_or_failed_candidates_survive(self):
        bing = engine("broken")
        pipeline = self.build(bing=bing)
        with patch.object(media, "fetch_public_resource", side_effect=OSError("offline")):
            for _ in range(2):
                self.assertEqual((await pipeline.find_unique_image_media("cat"))[0], "all_failed")
        self.assertEqual(bing.search_images.await_count, 2)
        self.assertFalse(pipeline._image_history)
        self.assertFalse(pipeline._inflight_urls)

    async def test_unavailable_optional_provider_does_not_stop_fallback(self):
        pipeline = self.build(bing=None, sogou=engine("usable"))
        with patch.object(media, "fetch_public_resource", return_value=IMAGE):
            self.assertEqual((await pipeline.find_unique_image("cat")).engine, "sogou")

    async def test_two_calls_with_two_urls_download_concurrently_and_reserve_distinct_links(self):
        pipeline = self.build(bing=engine("a", "b"))
        entered = set()
        running = asyncio.Event()

        async def download(url, **kwargs):
            entered.add(url)
            if len(entered) == 2:
                running.set()
            await asyncio.wait_for(running.wait(), 1)
            return IMAGE

        with patch.object(media, "fetch_public_resource", side_effect=download) as get:
            outcomes = await asyncio.gather(*(pipeline.find_unique_image("cat") for _ in range(2)))
        self.assertEqual(get.await_count, 2)
        self.assertEqual({outcome.url for outcome in outcomes}, entered)
        self.assertEqual(len(entered), 2)
        self.assertFalse(pipeline._inflight_urls)

    async def test_stalled_batch_keeps_two_slower_valid_candidates_and_respects_three_slots(self):
        pipeline = self.build(bing=engine("slow-valid", "slow", "third", "fourth", "fifth"))
        pipeline._backend.user_agents = ["fixture-agent"]
        active = peak = 0

        async def download(url, **kwargs):
            nonlocal active, peak
            self.assertEqual(kwargs["user_agent"], "fixture-agent")
            active += 1
            peak = max(active, peak)
            try:
                if url.endswith("slow-valid"):
                    await asyncio.sleep(0.15)
                    return IMAGE
                await asyncio.Future()
            finally:
                active -= 1

        with (
            patch.object(media.random, "shuffle"),
            patch.object(media, "_STALL_DELAY", 0.02),
            patch.object(media, "fetch_public_resource", side_effect=download) as get,
        ):
            result = await asyncio.wait_for(pipeline.find_unique_image("cat"), 1)
        self.assertEqual(result.url, "https://example.org/slow-valid")
        self.assertEqual((peak, active, get.await_count), (3, 0, 4))

    async def test_replacement_has_time_to_finish_a_normal_download(self):
        pipeline = self.build(bing=engine("a", "b", "c", "winner", "last"))

        async def download(url, **kwargs):
            if url.endswith("winner"):
                await asyncio.sleep(0.12)
                return IMAGE
            if url.endswith("last"):
                raise ValueError("not an image")
            await asyncio.Future()

        with (
            patch.object(media.random, "shuffle"),
            patch.object(media, "_STALL_DELAY", 0.02),
            patch.object(media, "fetch_public_resource", side_effect=download) as get,
        ):
            outcome = await asyncio.wait_for(pipeline.find_unique_image("cat"), 1)
        self.assertEqual(outcome.url, "https://example.org/winner")
        self.assertEqual(get.await_count, 4)
        self.assertFalse(pipeline._inflight_urls)

    async def test_all_engines_share_download_limit_and_reserve_a_fallback_slot(self):
        pipeline = self.build(bing=engine(*(str(n) for n in range(10))), sogou=engine("ok"))

        async def download(url, **kwargs):
            if url.endswith("ok"):
                return IMAGE
            raise ValueError("not image")

        with patch.object(media, "fetch_public_resource", side_effect=download) as get:
            result = await pipeline.find_unique_image("cat")
        self.assertEqual(result.engine, "sogou")
        self.assertEqual(get.await_count, 8)

    async def test_opt_in_races_only_free_engines_and_cancels_slow_lookup(self):
        first, second = engine("first"), engine("second")
        pipeline = self.build(bing=first, sogou=second)
        pipeline._backend.parallel_fallback = True
        cancelled = asyncio.Event()

        async def slow(*args):
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        first.search_images.side_effect = slow
        with patch.object(media, "_HEDGE_DELAY", 0.02), patch.object(media, "fetch_public_resource", return_value=IMAGE):
            outcome = await asyncio.wait_for(pipeline.find_unique_image("cat"), 1)
        self.assertEqual((outcome.engine, outcome.url), ("sogou", "https://example.org/second"))
        self.assertTrue(cancelled.is_set())
        self.assertFalse(pipeline._candidates._inflight)

    async def test_cancellation_releases_reserved_urls(self):
        pipeline = self.build(bing=engine("a"))
        started = asyncio.Event()

        async def wait_for_cancel(*args, **kwargs):
            started.set()
            await asyncio.Future()

        with patch.object(media, "fetch_public_resource", side_effect=wait_for_cancel):
            search = asyncio.create_task(pipeline.find_unique_image("cat"))
            await asyncio.wait_for(started.wait(), 1)
            reserved = pipeline._inflight_urls["cat"]
            search.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await search
            self.assertFalse(reserved.urls)
        with patch.object(media, "fetch_public_resource", return_value=IMAGE):
            self.assertEqual((await pipeline.find_unique_image("cat")).status, "ok")

    async def test_history_capacity_and_blank_queries(self):
        bing = engine("a")
        pipeline = self.build(bing=bing)
        self.assertEqual((await pipeline.find_unique_image_media("  "))[0], "no_results")
        bing.search_images.assert_not_awaited()
        with patch.object(pipeline, "_race", return_value=("b64", "https://example.org/a", "image/png")):
            for i in range(201):
                await pipeline.find_unique_image_media(f"q{i}")
        self.assertEqual(len(pipeline._image_history), 200)
        self.assertIsNone(pipeline._image_history.get("q0"))
