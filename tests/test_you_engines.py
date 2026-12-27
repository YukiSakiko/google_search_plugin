"""You 搜索、图片与并发正文读取的协议回归测试。"""

from __future__ import annotations

from unittest.mock import patch
import asyncio
import json
import unittest

from provider_http import response_context, session_context

from plugins.google_search_plugin.core.urls import is_http_url
from plugins.google_search_plugin.search_engines.you import (
    YouContentsClient,
    YouImagesEngine,
    YouLiveNewsEngine,
    YouSearchEngine,
)

_CONFIG = {"api_keys": ["fixture"], "max_results": 3}
_A = "https://example.com/a"
_B = "https://example.com/b"


class YouApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_contents_validates_each_unique_string_once_and_stops_at_the_first_complete_batch(self):
        rows = [{"url": _A, "markdown": ""}, {"url": _A, "markdown": "first"}, {"url": _A, "markdown": "last"}]
        context, session = session_context(response_context(rows))
        with (
            patch("aiohttp.ClientSession", return_value=context),
            patch("plugins.google_search_plugin.search_engines.you.is_http_url", wraps=is_http_url) as validate,
        ):
            content = await YouContentsClient(_CONFIG).fetch_contents([_A, _A, None, "bad", "bad", [], _A])
        self.assertEqual(content, {_A: "first"})
        self.assertEqual(validate.call_count, 2)
        self.assertEqual(session.post.call_args.kwargs["json"]["urls"], [_A])

    async def test_search_livecrawl_metadata_and_plain_text_json(self) -> None:
        web = [
            None,
            {"title": 1, "url": "https://bad.example"},
            {
                "title": "A",
                "url": _A,
                "snippets": [None, " ", "first", "second"],
                "contents": {"markdown": "first\nsecond", "html": "other"},
            },
        ]
        news = [{"url": _A, "title": "A again"}, {"title": "B", "url": _B, "description": "brief"}]
        response = response_context({"results": {"web": web, "news": news}}, headers={"Content-Type": "text/plain"})
        context, session = session_context(response)
        client = YouSearchEngine({**_CONFIG, "offset": -1, "livecrawl": "web", "language": "  ", "country": "CN"})
        with (
            patch("aiohttp.ClientSession", return_value=context),
            patch("plugins.google_search_plugin.search_engines.api_base.json.loads", wraps=json.loads) as loads,
        ):
            results = await client.search(" query ", 0)
        loads.assert_called_once()
        self.assertEqual([(r.title, r.snippet, r.rank) for r in results], [("A", "first", 0), ("B", "brief", 1)])
        self.assertEqual(results[0].content, "first\nsecond")
        args, kwargs = session.get.call_args
        self.assertEqual(args[0], "https://ydc-index.io/v1/search")
        self.assertEqual(
            kwargs["params"], {"query": "query", "count": 3, "offset": 0, "livecrawl": "web", "country": "CN"}
        )
        self.assertEqual(kwargs["headers"]["X-API-Key"], "fixture")
        self.assertFalse(kwargs["allow_redirects"])
        response.__aenter__.return_value.content.iter_chunked.assert_called_once()

    async def test_live_news_and_images_skip_bad_entries_before_limiting(self) -> None:
        responses = [
            {"news": {"results": [None, {"title": "A", "url": _A}, {"title": "B", "url": _B}]}},
            {"images": {"results": [{"image_url": "not-url"}, {"image_url": _A, "page_url": _B, "title": "A"}]}},
        ]
        context, session = session_context(*(response_context(body) for body in responses))
        with patch("aiohttp.ClientSession", return_value=context):
            news = await YouLiveNewsEngine(_CONFIG).search("news", 1)
            images = await YouImagesEngine(_CONFIG).search_images("test", 1)
        self.assertEqual([r.url for r in news], [_A])
        self.assertEqual(images, [{"image": _A, "title": f"A ({_B})", "thumbnail": _A}])
        self.assertEqual(session.get.call_args_list[0].args[0], "https://api.ydc-index.io/livenews")
        self.assertEqual(session.get.call_args_list[0].kwargs["params"], {"q": "news", "count": 1})
        self.assertEqual(session.get.call_args_list[1].args[0], "https://image-search.ydc-index.io/images")
        self.assertEqual(session.get.call_args_list[1].kwargs["params"], {"q": "test"})

    async def test_invalid_inputs_skip_all_network_requests(self) -> None:
        with patch("aiohttp.ClientSession", side_effect=AssertionError("unexpected network")):
            self.assertEqual(await YouSearchEngine(_CONFIG).search("   ", 1), [])
            self.assertEqual(await YouLiveNewsEngine(_CONFIG).search("   ", 1), [])
            self.assertEqual(await YouImagesEngine(_CONFIG).search_images("   ", 1), [])
            self.assertEqual(await YouContentsClient(_CONFIG).fetch_contents(["", "file:///tmp/file"]), {})

    async def test_contents_deduplicates_and_reads_three_batches_on_a_shared_session(self) -> None:
        urls = [f"https://example.com/{i}" for i in range(25)]
        context, session = session_context()
        active = peak = 0
        all_active = asyncio.Event()

        def send(endpoint, **kwargs):
            self.assertEqual(endpoint, "https://ydc-index.io/v1/contents")
            self.assertFalse(kwargs["allow_redirects"])
            self.assertEqual(kwargs["json"]["format"], "html")
            batch = kwargs["json"]["urls"]

            async def read() -> str:
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                if active == 3:
                    all_active.set()
                await all_active.wait()
                active -= 1
                return json.dumps(
                    [
                        *({"url": url, "html": url, "markdown": "wrong"} for url in batch),
                        {"url": "https://unexpected.example/", "html": "not requested"},
                    ]
                )

            return response_context(reader=read)

        session.post.side_effect = send
        client = YouContentsClient({**_CONFIG, "format": "html"})
        with patch("aiohttp.ClientSession", return_value=context) as factory:
            output = await asyncio.wait_for(client.fetch_contents([*urls, "", urls[1]]), 2)
        factory.assert_called_once()
        self.assertEqual(peak, 3)
        self.assertEqual(output, dict(zip(urls, urls, strict=True)))
        sizes = [len(req.kwargs["json"]["urls"]) for req in session.post.call_args_list]
        self.assertEqual(sizes, [10, 10, 5])

    async def test_parallel_invocations_do_not_exceed_three_inflight_batches_per_client(self) -> None:
        urls = [f"https://example.com/{i}" for i in range(65)]
        context, session = session_context()
        active = peak = 0

        async def read() -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return "[]"

        session.post.side_effect = lambda *_a, **_kw: response_context(reader=read)
        client = YouContentsClient(_CONFIG)
        with patch("aiohttp.ClientSession", return_value=context):
            await asyncio.gather(*(client.fetch_contents(urls) for _ in range(2)))
        self.assertEqual(peak, 3)
        self.assertEqual(session.post.call_count, 14)

    async def test_partial_success_survives_the_shared_contents_deadline(self) -> None:
        urls = [f"https://example.com/{i}" for i in range(11)]
        stalled_cancelled = asyncio.Event()

        async def stalled() -> str:
            try:
                await asyncio.Future()
            finally:
                stalled_cancelled.set()

        context, _ = session_context(
            response_context([{"url": urls[0], "markdown": "quick answer"}]), response_context(reader=stalled)
        )
        client = YouContentsClient({**_CONFIG, "timeout": 0.1})
        with patch("aiohttp.ClientSession", return_value=context):
            self.assertEqual(await asyncio.wait_for(client.fetch_contents(urls), 1), {urls[0]: "quick answer"})
        self.assertTrue(stalled_cancelled.is_set())
