from html import escape
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlencode, urlsplit
import asyncio
import unittest

from plugins.google_search_plugin.core.workers import WorkerPool
from plugins.google_search_plugin.search_engines import google


def card(url, title, snippet=""):
    block = f'<div class="ilUpNd H66NU">{snippet}</div>' if snippet else ""
    return (
        f'<div class="Gx5Zad"><div class="sHTlR"><a href="{escape(url)}"><div><h3>{title}</h3></div></a></div>'
        f'<div class="lQigmf">{block}</div></div>'
    )


class GoogleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.workers = WorkerPool()
        self.addCleanup(self.workers.close)
        self.engine = google.GoogleEngine({"_workers": self.workers, "language": "zh-cn", "max_results": 3})

    def test_regional_domains_language_and_query_preservation(self):
        target = "https://example.org/doc?x=one%26two&section=1%23a"
        for language, host, lr in (
            ("zh-cn", "www.google.com.hk", "lang_zh-CN"),
            ("zh-tw", "www.google.com.tw", "lang_zh-TW"),
            ("ja", "www.google.co.jp", "lang_ja"),
            ("en-GB", "www.google.co.uk", "lang_en"),
        ):
            with self.subTest(lang=language):
                engine = google.GoogleEngine({"language": language})
                parts = urlsplit(engine._build_url("test + #"))
                self.assertEqual(parts.hostname, host)
                self.assertEqual(parse_qs(parts.query)["q"], ["test + #"])
                self.assertEqual(parse_qs(parts.query)["lr"], [lr])
                href = f"https://{host}/url?" + urlencode({"q": target, "sa": "U"})
                self.assertEqual(engine._clean_url(href), target)
                other = "https://notgoogle.com/url?" + urlencode({"q": target})
                self.assertEqual(engine._clean_url(other), other)

    async def test_no_snippet_bleed_and_mixed_results_do_not_retry(self):
        html = (
            '<div class="search">'
            + card("https://www.google.com/search?q=internal", "internal")
            + card("/url?q=CAESopaque&uoh=3", "opaque")
            + card("https://www.google.com.hk/url?q=https%3A%2F%2Fone.example", "one", "first snippet")
            + '<div><a href="https://two.example/"><h3>second</h3></a></div>'
            + card("https://one.example", "duplicate", "ignored")
            + card("//three.example/path", "third", "third snippet")
            + card("https://four.example/", "fourth", "ignored")
            + "</div>"
        )
        with (
            patch.object(self.engine, "_fetch", return_value=(200, "https://www.google.com.hk/search", html)) as fetch,
            patch.object(google, "parse_html", wraps=google.parse_html) as parse,
        ):
            results = await self.engine.search("test", 0)
        self.assertEqual(
            [r.url for r in results], ["https://one.example", "https://two.example/", "https://three.example/path"]
        )
        self.assertEqual([r.snippet for r in results], ["first snippet", "", "third snippet"])
        self.assertEqual([r.rank for r in results], [0, 1, 2])
        self.assertEqual(fetch.await_count, 1)
        self.assertEqual(parse.call_count, 1)

    async def test_opaque_anchor_retries_once_with_one_tree_per_attempt(self):
        url = "https://www.google.com.hk/search"
        opaque = card("/url?q=CAESopaque&uoh=3", "opaque")
        valid = card("/url?url=https%3A%2F%2Fexample.org%2Fa", "title")
        with (
            patch.object(self.engine, "_fetch", side_effect=[(200, url, opaque), (200, url, valid)]) as fetch,
            patch.object(google, "parse_html", wraps=google.parse_html) as parse,
        ):
            self.assertEqual((await self.engine.search("test", 1))[0].url, "https://example.org/a")
        self.assertEqual(fetch.await_count, 2)
        self.assertEqual(parse.call_count, 2)
        with patch.object(self.engine, "_fetch", return_value=(200, url, opaque)) as blocked:
            self.assertEqual(await self.engine.search("test", 1), [])
        self.assertEqual(blocked.await_count, 2)
        with patch.object(self.engine, "_fetch", return_value=(200, url, "<title>q=CAES uoh=3</title>")) as no_link:
            self.assertEqual(await self.engine.search("uoh=3", 1), [])
        no_link.assert_awaited_once()

    def test_large_page_retains_early_plain_results_and_excludes_script_cards(self):
        padding = "<nav>item</nav>" * 800
        plain = '<a href="https://first.example/"><h3>first</h3></a>'
        hidden = "<script>const a='" + card("https://hidden.example/", "hidden") + "';</script>"
        second = card("https://example.org/doc?x=%26y%23#part", "second", "摘要")
        for prefix in ("", plain, hidden):
            with self.subTest(prefix=prefix[:10]):
                rows, opaque = self.engine._parse(padding + prefix + second, 3)
                self.assertFalse(opaque)
                self.assertEqual([r.title for r in rows], ["first", "second"] if prefix == plain else ["second"])
                self.assertEqual(rows[-1].snippet, "摘要")
                self.assertEqual(rows[-1].url, "https://example.org/doc?x=%26y%23#part")

    async def test_captcha_and_script_only_page_impose_bounded_cooldown(self):
        url = "https://www.google.com.hk/search"
        for response, duration in (
            ((302, "https://sorry.google.com/sorry/index", ""), 300),
            ((429, url, ""), 300),
            ((403, url, ""), 300),
            ((200, url, "<noscript></noscript><script>window.google;</script>" + "x" * 55000), 60),
        ):
            with self.subTest(response=response[:2]):
                engine = google.GoogleEngine({"_workers": self.workers})
                with (
                    patch.object(engine, "_fetch", return_value=response) as fetch,
                    patch.object(google, "time") as clock,
                ):
                    clock.monotonic.return_value = 100
                    self.assertEqual(await engine.search("text", 1), [])
                    clock.monotonic.return_value = 100 + duration - 1
                    self.assertEqual(await engine.search("text", 1), [])
                    fetch.assert_awaited_once()
                    clock.monotonic.return_value = 100 + duration
                    self.assertEqual(await engine.search("text", 1), [])
                    self.assertEqual(fetch.await_count, 2)

    async def test_consent_header_is_limited_to_known_google_search_endpoints(self):
        transport = MagicMock()
        session = transport.session.return_value
        session.get.return_value.__aenter__.return_value = MagicMock(
            status=302, headers={"Location": "https://outside.example/"}
        )
        engine = google.GoogleEngine({"_transport": transport})
        self.assertEqual(await engine.search("query", 1), [])
        session.get.assert_called_once()
        kwargs = session.get.call_args.kwargs
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["headers"]["Cookie"], "CONSENT=YES+")
        self.assertNotIn("Cookie", engine.headers)
        with self.assertRaises(ValueError):
            await engine._fetch("https://outside.example/search")
        session.get.assert_called_once()

    async def test_cancel_and_blank_queries(self):
        with patch.object(self.engine, "_fetch", side_effect=asyncio.CancelledError) as fetch:
            self.assertEqual(await self.engine.search("   ", 2), [])
            fetch.assert_not_awaited()
            with self.assertRaises(asyncio.CancelledError):
                await self.engine.search("query", 1)
