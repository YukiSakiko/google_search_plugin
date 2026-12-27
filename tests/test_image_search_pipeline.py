import asyncio
import base64
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

from plugins.google_search_plugin.config import GoogleSearchPluginConfig
from plugins.google_search_plugin.pipelines import image_search_pipeline as media
from plugins.google_search_plugin.pipelines.public_fetch import PublicResource
from provider_http import response_context, session_context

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
            engine_chain=SimpleNamespace(get_engine=engines.__getitem__),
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
            self.assertEqual((await pipeline.find_unique_image_b64("cat"))[0], "no_unique")
        bing.search_images.assert_awaited_once()

    async def test_slow_candidates_do_not_block_the_next_one_and_are_cancelled(self):
        pipeline = self.build(bing=engine("a", "b", "c", "winner"))
        cancelled = set()

        async def get(url, **kwargs):
            if url.endswith("winner"):
                return IMAGE
            try:
                await asyncio.Future()
            finally:
                cancelled.add(url)

        with patch.object(media.random, "shuffle"), patch.object(media, "fetch_public_resource", side_effect=get):
            status, data, url, mime = await asyncio.wait_for(pipeline.find_unique_image_media("cat"), 2)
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
            self.assertEqual((await pipeline.find_unique_image_media("cat"))[2], "https://example.org/a")
            self.assertEqual(pipeline.last_engine, "sogou")
            self.assertEqual((await pipeline.find_unique_image_media("cat"))[2], "https://example.org/b")
            self.assertEqual(pipeline.last_engine, "duckduckgo")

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
        self.assertFalse(pipeline._query_locks)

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
