from html import escape
from unittest.mock import MagicMock, patch
import asyncio
import json
import unittest

from plugins.google_search_plugin.core.compression import ResponseTooLarge
from plugins.google_search_plugin.core.workers import WorkerPool
from plugins.google_search_plugin.search_engines.bing import BingEngine
from plugins.google_search_plugin.search_engines.html_base import HtmlStatusError, result_section


def card(url, title, text=""):
    return (
        f'<li class="b_algo another"><h2><a href="{escape(url)}">{title}</a></h2>'
        f'<div class="b_caption"><p><span class="algoSlug_icon">translate</span>{text}</p></div></li>'
    )


class BingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pool = WorkerPool()
        self.addCleanup(self.pool.close)
        self.engine = BingEngine({"_workers": self.pool, "user_agents": ["fixture-agent"]})

    async def test_failed_variant_isolated_and_html_parses_exactly_one_result_per_url(self):
        redirect = "/ck/a?u=a1aHR0cHM6Ly9iYWlrZS5iYWlkdS5jb20vaXRlbS_nmb7luqY_ZnJvbT3pl67nrZQ"
        html = (
            card(redirect, "百度百科：网页", "高质量内容")
            + card(redirect, "百度重复")
            + card("https://www.example.org", "广告")
            + card("https://example.org/2", "测试", "百度")
        )
        with patch.object(self.engine, "_get_next_page", side_effect=[OSError("failed"), html]) as get:
            results = await self.engine.search("百度", 5)
        self.assertEqual(get.await_count, 2)
        self.assertEqual(
            [r.url for r in results], ["https://baike.baidu.com/item/百度?from=问答", "https://example.org/2"]
        )
        self.assertEqual(results[0].snippet, "高质量内容")
        self.assertEqual(results[0].snippet, results[0].abstract)

    async def test_non_cjk_query_does_not_route_underscore_keywords_to_chinese_market(self):
        with patch.object(
            self.engine, "_get_next_page", return_value=card("https://python.org", "Python asyncio")
        ) as get:
            self.assertEqual(len(await self.engine.search("python asyncio_timeout", 0)), 1)
        self.assertEqual(get.await_args.kwargs, {"base_url": "https://www.bing.com", "market": ""})
        self.assertEqual(self.engine._build_keywords("如何"), [])
        self.assertEqual(self.engine._parse_page_results(card("https://x.org", "unrelated"), ["org"], 1), [])

    def test_large_result_section_skips_navigation_without_promoting_script_or_comment_cards(self):
        padding = "<nav>nav item</nav>" * 500
        fake = '<ol id="b_results">' + card("https://fake.example", "fake") + "</ol>"
        first = card("https://example.org/page?q=a%26b", "first")
        second = '<ol id="b_results">' + card("https://second.example.org/", "second") + "</ol>"
        for prefix in ("", f"<script>var t = '{fake}';</script>", f"<!-- {fake} -->", f"<div title='{fake}'></div>"):
            with self.subTest(prefix=prefix[:10]):
                rows = self.engine._parse_page_results(padding + prefix + first + second, [], 2)
                self.assertEqual([r.title for r in rows], ["first", "second"])
                self.assertEqual(rows[0].url, "https://example.org/page?q=a%26b")

    def test_result_section_retains_full_markup_for_literal_tags_and_attributes(self):
        from plugins.google_search_plugin.search_engines.bing import _CONTAINER

        marker = '<ol id="b_results">'
        padding = "<nav>other</nav>" * 600
        for start in ("<iframe>", "<XMP>", "<!--", "<script>", "<div title='"):
            with self.subTest(start=start):
                html = padding + start + marker
                self.assertIs(result_section(html, _CONTAINER), html)
        clean = padding + "<script>alert('ok')</script>" + marker
        self.assertEqual(result_section(clean, _CONTAINER), marker)

    async def test_empty_html_and_rate_limits_only_cool_down_the_affected_variant(self):
        html = card("https://example.org", "搜索测试")
        with patch.object(
            self.engine, "_get_next_page", side_effect=["<html>empty</html>", HtmlStatusError(429), html, html]
        ) as get:
            self.assertEqual(len(await self.engine.search("搜索测试", 1)), 1)
            self.assertEqual(len(await self.engine.search("搜索测试", 1)), 1)
            self.assertEqual(get.await_count, 4)
            self.assertEqual(get.await_args.kwargs["market"], "")

    async def test_two_consecutive_empty_cn_pages_demote_cn_for_ten_minutes(self):
        valid = card("https://site.example", "搜索测试")
        cn, www = self.engine.base_urls
        with (
            patch("plugins.google_search_plugin.search_engines.bing.time") as clock,
            patch.object(self.engine, "_get_next_page", side_effect=["", valid, "", valid, valid, valid]) as get,
        ):
            for now in (100, 130, 729, 730):
                clock.monotonic.return_value = now
                self.assertEqual(len(await self.engine.search("搜索测试", 1)), 1)
        self.assertEqual([call.kwargs["base_url"] for call in get.await_args_list], [cn, www, cn, www, www, cn])

    async def test_cn_stays_available_after_demotion_and_recovers_on_success(self):
        valid = card("https://site.example", "搜索测试")
        cn, www = self.engine.base_urls
        self.engine._cn_demoted_until = 1000
        with (
            patch("plugins.google_search_plugin.search_engines.bing.time") as clock,
            patch.object(self.engine, "_get_next_page", side_effect=[HtmlStatusError(503), "", valid, valid]) as get,
        ):
            clock.monotonic.return_value = 10
            for _ in range(2):
                self.assertEqual(len(await self.engine.search("搜索测试", 1)), 1)
        self.assertEqual([call.kwargs["base_url"] for call in get.await_args_list], [www, www, cn, cn])

    async def test_stalled_first_region_leaves_time_for_www(self):
        self.engine.TIMEOUT = 0.45

        async def fetch(url, **_options):
            if url.startswith("https://cn.bing.com"):
                await asyncio.Future()
            if "images/search" in url:
                return '<a class="iusc"><img src="https://img.example/photo.jpg"></a>'
            return card("https://site.example", "搜索测试")

        with patch.object(self.engine, "_get_html", side_effect=fetch) as get:
            self.assertEqual(len(await self.engine.search("搜索测试", 1)), 1)
            self.assertEqual(len(await self.engine.search_images("搜索测试", 1)), 1)
        self.assertEqual(get.await_count, 4)

    async def test_malformed_images_do_not_consume_limit_or_block_domain_fallback(self):
        image = "https://img.example.org/photo.jpg"
        html = (
            '<a class="iusc" m="broken"><img src="data:image/png;base64,AA"></a>'
            + f"""<a class="iusc" m='{json.dumps({"murl": image, "t": "Photo"})}'></a>"""
            + '<a class="iusc"><img data-src="//example.org/b.jpg" alt="B"></a>'
        )
        with patch.object(self.engine, "_get_html", side_effect=["invalid", html]) as get:
            results = await self.engine.search_images("query", 2)
        self.assertEqual(get.await_count, 2)
        self.assertEqual(results[0], {"image": image, "title": "Photo", "thumbnail": image})
        self.assertEqual(results[1]["image"], "https://example.org/b.jpg")

    def test_image_metadata_fast_path_honors_attribute_order_entities_and_result_limit(self):
        def link(url, title):
            fields = json.dumps({"t": title, "murl": url, "turl": "//thumb.example/1"})
            return f'<a data-x=" > " m="{escape(fields)}" class="item iusc other"></a>'

        first = "https://img.example/a?x=1&y=%26"
        fake = link("https://fake.example/", "fake")
        html = (
            f"<!-- {fake} --><script>var card = {fake!r};</script>"
            + link(first, 'A "B" & <C>')
            + link(first, "duplicate")
            + link("//img.example/b", "second")
            + '<a class="iusc" m="broken"></a>'
        )
        with patch("plugins.google_search_plugin.search_engines.bing.parse_html", side_effect=AssertionError("DOM")):
            rows = self.engine._parse_images(html, self.engine.base_urls[1], "q", 2)
        self.assertEqual([r["image"] for r in rows], [first, "https://img.example/b"])
        self.assertEqual(rows[0]["title"], 'A "B" & <C>')
        self.assertEqual(rows[0]["thumbnail"], "https://thumb.example/1")

    async def test_external_cancellation_is_not_swallowed(self):
        with (
            patch.object(self.engine, "_get_next_page", side_effect=asyncio.CancelledError),
            self.assertRaises(asyncio.CancelledError),
        ):
            await self.engine.search("query", 1)


class HtmlTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_shared_pool_gets_distinct_headers_and_rejects_untrusted_redirect(self):
        session = MagicMock()
        response = MagicMock(status=302, headers={"Location": "http://127.0.0.1/private"})
        session.get.return_value.__aenter__.return_value = response
        transport = MagicMock()
        transport.session.return_value = session
        engine = BingEngine({"_transport": transport, "user_agents": ["fixture-ua"]})
        initial = engine.headers.copy()
        with self.assertRaises(HtmlStatusError):
            await engine._get_next_page("query", base_url=engine.base_urls[0], market="zh-CN")
        session.get.assert_called_once()
        kwargs = session.get.call_args.kwargs
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["headers"]["User-Agent"], "fixture-ua")
        self.assertEqual(kwargs["headers"]["Accept-Language"], "zh-CN,zh;q=0.9")
        self.assertEqual(engine.headers, initial)
        self.assertNotIn("query", kwargs["headers"]["Referer"])
        with self.assertRaises(ValueError):
            await engine._get_html("https://example.org/")
        session.get.assert_called_once()

    async def test_content_length_hard_cap_rejects_oversized_search_pages(self):
        transport = MagicMock()
        session = transport.session.return_value
        response = MagicMock(status=200, content_length=4 * 1024 * 1024 + 1)
        session.get.return_value.__aenter__.return_value = response
        engine = BingEngine({"_transport": transport})
        with self.assertRaises(ResponseTooLarge):
            await engine._get_html("https://www.bing.com/search?q=1")
        response.content.iter_chunked.assert_not_called()
