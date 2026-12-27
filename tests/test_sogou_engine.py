from unittest.mock import AsyncMock, patch
import asyncio
import json
import unittest

from plugins.google_search_plugin.config import EnginesSection, SearchBackendSection
from plugins.google_search_plugin.core.workers import WorkerPool
from plugins.google_search_plugin.pipelines.engine_chain import EngineChain
from plugins.google_search_plugin.search_engines.sogou import SogouEngine


def card(href, label):
    return f'<div class="vrwrap"><h3><a href="{href}">{label}</a></h3><div class="fz-mid p">摘要</div></div>'


class SogouTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.workers = WorkerPool()
        self.addCleanup(self.workers.close)
        self.engine = SogouEngine({"_workers": self.workers, "max_results": 15})

    async def test_redirect_deduplication_preserves_contiguous_rank(self):
        source = card("/link?url=1", "1") + card("/link?url=2", "2") + card("https://site.example/", "3")
        with (
            patch.object(self.engine, "_get_next_page", return_value=source),
            patch.object(self.engine, "_parse_sogou_redirect", return_value="https://example.org/"),
        ):
            rows = await self.engine.search("query", 5)
        self.assertEqual([(row.title, row.rank) for row in rows], [("1", 0), ("3", 1)])

    async def test_captcha_does_not_trigger_more_network_requests(self):
        with patch.object(
            self.engine, "_request_html", return_value=(302, "https://www.sogou.com/captcha/", "")
        ) as fetch:
            self.assertEqual(await self.engine.search("query", 3), [])
            self.assertEqual(await self.engine.search("other", 3), [])
            fetch.assert_awaited_once()
            self.assertFalse(fetch.await_args.kwargs["follow"])

    async def test_concurrent_redirects_preserve_order_with_per_item_failures(self):
        active = peak = 0
        urls = [f"/link?url={index}" for index in range(12)]
        urls[1] = "https://www.sogou.com/link?url=1"
        urls[2] = "//m.sogou.com/link?url=2"
        urls += ["https://notsogou.com/link?url=12", "https://site.example/a?q=a%26b%23"]
        body = '<div class="results">' + "".join(card(url, str(i)) for i, url in enumerate(urls)) + "</div>"

        async def resolve(url):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
                idx = url.rsplit("=", 1)[-1]
                if idx == "0":
                    raise OSError("one broken link")
                return f"https://result.example/{idx}"
            finally:
                active -= 1

        with (
            patch.object(self.engine, "_get_next_page", AsyncMock(return_value=body)),
            patch.object(self.engine, "_parse_sogou_redirect", side_effect=resolve) as redirects,
        ):
            rows = await self.engine.search("query", 15)
        self.assertEqual(redirects.await_count, 12)
        self.assertGreater(peak, 1)
        self.assertLessEqual(peak, 6)
        self.assertEqual(rows[0].url, "https://www.sogou.com/link?url=0")
        self.assertEqual(rows[1].url, "https://result.example/1")
        self.assertEqual(rows[1].snippet, "摘要")
        self.assertEqual([r.url for r in rows[-2:]], urls[-2:])
        self.assertEqual([r.title for r in rows], [str(i) for i in range(14)])

    async def test_redirect_targets_are_returned_without_following_them(self):
        url = "https://www.sogou.com/link?url=a"
        for response, expected in (
            ((302, "https://site.example/doc", ""), "https://site.example/doc"),
            (
                (200, url, r'<script>window.location.replace("https:\/\/a.example\/a?q=abc%26d")</script>'),
                "https://a.example/a?q=abc%26d",
            ),
            ((200, url, "<script>location.href='//example.org/page'</script>"), "https://example.org/page"),
            ((200, url, "<script>location.href='javascript:bad()'</script>"), url),
            ((200, url, "no script"), url),
        ):
            with (
                self.subTest(response=response),
                patch.object(self.engine, "_request_html", return_value=response) as get,
            ):
                self.assertEqual(await self.engine._parse_sogou_redirect(url), expected)
                get.assert_awaited_once_with(url, follow=False, max_bytes=128 * 1024)

    async def test_shared_timeout_keeps_ready_links_and_joins_cancelled_requests(self):
        self.engine.TIMEOUT = 0.06
        cancelled = asyncio.Event()

        async def stalled(url):
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        with (
            patch.object(
                self.engine,
                "_get_next_page",
                return_value=card("/link?url=1", "1") + card("https://other.example/", "2"),
            ),
            patch.object(self.engine, "_parse_sogou_redirect", side_effect=stalled),
        ):
            rows = await asyncio.wait_for(self.engine.search("query", 0), 1)
        self.assertTrue(cancelled.is_set())
        self.assertEqual([row.title for row in rows], ["1", "2"])

    async def test_engine_chain_keeps_ready_results_when_redirect_stalls(self):
        backend = SearchBackendSection(engine_order=["sogou"], timeout=1)
        chain = EngineChain(EnginesSection(sogou_enabled=True), backend, workers=self.workers)
        cancelled = asyncio.Event()

        async def stalled(url):
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        page = card("/link?url=1", "第一条") + card("https://site.example/", "第二条")
        with (
            patch.object(chain.sogou, "_get_next_page", return_value=page),
            patch.object(chain.sogou, "_parse_sogou_redirect", side_effect=stalled),
        ):
            response = await chain.search_with_fallback("query", 2)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(response.engine, "sogou")
        self.assertEqual(
            [row.url for row in response.results], ["https://www.sogou.com/link?url=1", "https://site.example/"]
        )

    async def test_external_cancellation_while_resolving_does_not_return_partial_results(self):
        started = asyncio.Event()

        async def stalled(url):
            started.set()
            await asyncio.Future()

        with (
            patch.object(self.engine, "_get_next_page", return_value=card("/link?url=1", "第一条")),
            patch.object(self.engine, "_parse_sogou_redirect", side_effect=stalled),
        ):
            task = asyncio.create_task(self.engine.search("query", 2))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_images_filter_before_limit_and_always_return_list(self):
        body = json.dumps(
            {
                "success": True,
                "items": [
                    None,
                    {"pic_url": "data:image/png,ABC"},
                    {"picUrl": "//site.example/main.jpg", "thumbUrl": "invalid"},
                ],
            }
        )
        fixture = '<div class="img-box"><img src="data:invalid"></div><a class="pic"><img src="/valid.jpg"></a>'
        for raw, expected in (
            ("{}", []),
            ('{"success":true,"items":null}', []),
            (body, ["https://site.example/main.jpg"]),
            (fixture, ["https://pic.sogou.com/valid.jpg"]),
        ):
            with self.subTest(raw=raw), patch.object(self.engine, "_get_html", return_value=raw):
                items = await self.engine.search_images("query", 1)
                self.assertEqual([item["image"] for item in items], expected)
                self.assertEqual([item["thumbnail"] for item in items], expected)
