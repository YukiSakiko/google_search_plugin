"""Bing 识图同时支持旧版 SBI 和新面板，不把图片首页当作搜索结果。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit
import asyncio
import base64
import gzip
import json
import sys
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer
from curl_cffi import requests

from plugins.google_search_plugin.pipelines.reverse_image_pipeline import format_reverse_image_output
from plugins.google_search_plugin.search_engines.reverse_image import bing_visual as bing
from plugins.google_search_plugin.search_engines.reverse_image.bing_visual import BingVisualEngine

_IMAGE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)
_SEARCH = "/search?bcid=current&q=red+star"
_INTERMEDIATE = "/images/search?iss=sbiupload&insightsToken=one"
_UNRELATED = """<a m='{"t":"Generic","purl":"https://example.org/irrelevant"}'></a>"""


def card(url: str, title: str = "Red star") -> str:
    return f"""<div class="iacfmit">
        <a class="iacf_imglnk" href="/images/search?id=unrelated"></a>
        <div class="iacf_tt"><a href="/images/search?q=gallery">{title}</a></div>
        <a class="iacf_dm" href="{url}">example.org</a></div>"""


def response(status=200, location="", body=""):
    async def send(method, url, **kwargs):
        kwargs["content_callback"](body.encode())
        return SimpleNamespace(status_code=status, headers={"location": location}, cookies={})

    return send


class BingVisualTests(unittest.IsolatedAsyncioTestCase):
    def test_script_comment_and_unrelated_cards_are_never_result_panels(self):
        fake = '<section id="mmwebvsi">' + _UNRELATED + "</section>"
        prefix = "<nav>Navigation</nav>" * 500
        document = prefix + f"<script>var html = `{fake}`</script><!-- {fake} -->" + _UNRELATED
        self.assertEqual(BingVisualEngine.parse_sbi_html(document, 8, legacy=False), [])
        embedded = prefix + """<div title='<div id="mmwebvsi">'>""" + _UNRELATED + "</div>"
        self.assertEqual(BingVisualEngine.parse_sbi_html(embedded, 8, legacy=False), [])
        with self.assertRaises(bing.ChallengeError):
            BingVisualEngine.parse_sbi_html('<h1>Verify <span>you are human</span></h1>' + prefix + fake)
        with self.assertRaises(bing.ChallengeError):
            BingVisualEngine.parse_sbi_html('<div id="b_captcha"></div>' + prefix + fake)

    def engine(self, *responses):
        engine = BingVisualEngine(language="zh-CN")
        actions = iter(responses)

        async def send(*args, **kwargs):
            return await next(actions)(*args, **kwargs)

        engine._client = SimpleNamespace(request=AsyncMock(side_effect=send), close=AsyncMock())
        self.addAsyncCleanup(engine.aclose)
        return engine

    def test_legacy_sbi_json_aliases_order_and_limits(self):
        items = [
            {"purl": "https://www.bing.com/images/search?q=abc"},
            {"t": "肥鱼造反证据存档", "purl": "https://www.bilibili.com/video/BV1xx/", "dm": "bilibili.com"},
            {"purl": "https://www.bilibili.com/video/BV1xx/?utm_source=tracking"},
            {"name": "Source", "hostPageUrl": "https://example.org/ok", "desc": "Details"},
        ]
        doc = "<a m='bad purl'></a>" + "".join(f"<a m='{json.dumps(item)}'></a>" for item in items)
        matches = BingVisualEngine.parse_sbi_html(doc, 2)
        self.assertEqual([item.title for item in matches], ["肥鱼造反证据存档", "Source"])
        self.assertEqual(matches[0].source, "bilibili.com")
        self.assertEqual(matches[1].snippet, "Details")
        self.assertEqual(BingVisualEngine.parse_sbi_html(doc, 1), matches[:1])
        self.assertEqual(BingVisualEngine.parse_sbi_html(doc, 0), [])
        single = BingVisualEngine.parse_sbi_html(f"<a m='{json.dumps(items[-1])}'></a>")
        self.assertEqual([item.url for item in single], ["https://example.org/ok"])

    async def test_panel_uses_only_current_sources_and_unwraps_tracking(self):
        url = "https://www.example.org/post?from=drawing%26art&utm_source=bing"
        encoded = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
        rows = (
            card("https://www.bing.com/images/search?q=red")
            + card("https://www.bing.com/ck/a?u=a1!!")
            + card("/ck/a?u=a1" + encoded, "Red star\nillustration")
            + card(url)
            + card("https://example.net/two")
        )
        for attr in ('id="mmwebvsi"', 'class="other acfMmWebVsi"'):
            page = _UNRELATED + card("https://example.org/ad") + f"<div {attr}>{rows}</div>"
            engine = self.engine(response(302, _SEARCH), response(body=page))
            source = "https://example.org/red%26star.png"
            result = await engine.search(image_url=source, max_results=2)
            self.assertEqual(result.tags, ["red star"])
            self.assertEqual(len(result.matches), 2)
            self.assertEqual(result.matches[0].url, "https://www.example.org/post?from=drawing%26art")
            self.assertEqual(result.matches[0].title, "Red star illustration")
            self.assertEqual(result.matches[0].source, "example.org")
            first, second = engine._client.request.await_args_list
            self.assertEqual(first.args[0], "GET")
            self.assertEqual(parse_qs(urlsplit(first.args[1]).query)["q"], ["imgurl:" + source])
            self.assertIsNone(first.kwargs["multipart"])
            self.assertEqual(second.args, ("GET", "https://www.bing.com" + _SEARCH))

    async def test_upload_is_closed_before_following_legacy_result(self):
        form = Mock()

        async def follow(*args, **kwargs):
            form.close.assert_called_once()
            html = """<div id="mmwebvsi"><a m='{"t":"Example","purl":"https://example.org/result"}'></a></div>"""
            return await response(body=_UNRELATED + html)(*args, **kwargs)

        engine = self.engine(response(302, _INTERMEDIATE), follow)
        with patch("curl_cffi.CurlMime", return_value=form):
            result = await engine.search(image_bytes=_IMAGE)
        self.assertEqual(result.matches[0].url, "https://example.org/result")
        first, second = engine._client.request.await_args_list
        self.assertEqual(first.args[0], "POST")
        self.assertEqual(parse_qs(urlsplit(first.args[1]).query)["iss"], ["sbiupload"])
        form.addpart.assert_any_call("imageBin", data=base64.b64encode(_IMAGE))
        self.assertIsNone(second.kwargs["multipart"])
        form.close.assert_called_once()

    async def test_refuses_gallery_wrong_host_and_ambiguous_ids_before_following(self):
        for target in (
            "https://www.bing.com/images?FORM=gallery",
            "https://www.bing.com/images/search?q=ordinary",
            "https://www.bing.com/search?q=normal",
            "https://www.bing.com/search?bcid=",
            "https://www.bing.com/search?bcid=current&bcid=another",
            "https://www.bing.com.other.org/search?bcid=current",
            "http://www.bing.com/search?bcid=current",
            "https://www.bing.com:8888/search?bcid=current",
            "//127.0.0.1/images/search?insightsToken=one",
            "https://a:b@www.bing.com/images/search?insightsToken=one",
        ):
            with self.subTest(target=target):
                engine = self.engine(response(302, target))
                result = await engine.search(image_bytes=_IMAGE)
                self.assertFalse(result.has_useful_data)
                self.assertTrue(result.error)
                engine._client.request.assert_awaited_once()
        for first, second in (
            (_SEARCH, "/search?bcid=other&q=another"),
            (_SEARCH, _INTERMEDIATE),
            (_INTERMEDIATE, "/images/search?insightsToken=other"),
        ):
            engine = self.engine(response(302, first), response(302, second))
            self.assertFalse((await engine.search(image_bytes=_IMAGE)).has_useful_data)
            self.assertEqual(engine._client.request.await_count, 2)

    async def test_generic_http_200_and_unrelated_recommendations_are_not_matches(self):
        for steps in (
            (response(body=_UNRELATED),),
            (response(302, _INTERMEDIATE), response(body=_UNRELATED)),
            (response(302, "/search?bcid=one&q=visual+search"), response(body=_UNRELATED)),
            (response(302, "/search?bcid=one&q=imgurl:private"), response(body=_UNRELATED)),
        ):
            engine = self.engine(*steps)
            result = await engine.search(image_bytes=_IMAGE)
            self.assertFalse(result.has_useful_data)
            self.assertTrue(result.error)

        engine = self.engine(response(302, _SEARCH), response(body=_UNRELATED))
        result = await engine.search(image_bytes=_IMAGE)
        self.assertFalse(result.matches)
        self.assertEqual(result.tags, ["red star"])
        text = format_reverse_image_output(result)
        self.assertIn("必应推测的检索词", text)
        self.assertIn("只能作为线索", text)
        self.assertNotIn("关联网页", text)

    async def test_challenges_stop_further_requests_and_clean_multipart(self):
        for item in (
            response(302, "https://login.live.com/"),
            response(403),
            response(429),
            response(body="<form id='captcha-form'>"),
            response(body="<title>One last step. Verify you are human</title>"),
        ):
            engine = self.engine(item)
            with patch("curl_cffi.CurlMime") as mime:
                for _ in range(2):
                    self.assertTrue((await engine.search(image_bytes=_IMAGE)).captcha_triggered)
                mime.return_value.close.assert_called_once()
            engine._client.request.assert_awaited_once()

    async def test_errors_close_multipart_and_never_log_credentials(self):
        engine = self.engine()
        request = engine._client.request
        request.side_effect = OSError("user:secret@proxy")
        self.assertFalse((await engine.search(image_bytes=b"html")).has_useful_data)
        request.assert_not_called()
        with patch("curl_cffi.CurlMime") as mime, self.assertLogs(level="WARNING") as logs:
            result = await engine.search(image_bytes=_IMAGE)
            mime.return_value.close.assert_called_once()
        self.assertNotIn("secret", str(logs.output) + result.error)
        request.side_effect = asyncio.CancelledError
        with patch("curl_cffi.CurlMime") as mime:
            with self.assertRaises(asyncio.CancelledError):
                await engine.search(image_bytes=_IMAGE)
            mime.return_value.close.assert_called_once()
        client = engine._client
        await engine.aclose()
        await engine.aclose()
        client.close.assert_awaited_once()
        self.assertTrue((await engine.search(image_bytes=_IMAGE)).error)
        self.assertEqual(request.await_count, 2)

    async def test_real_curl_upload_isolates_cookies_limits_decoded_bytes_and_recovers_after_cancel(self):
        from plugins.google_search_plugin.tools.probe_reverse_image import _trace_bing

        requests_seen = []
        started, resume = asyncio.Event(), asyncio.Event()
        payloads = {"star": _IMAGE + b"a", "smile": _IMAGE + b"b"}

        async def serve(request):
            token = request.cookies.get("test")
            requests_seen.append((request.path, token))
            if request.method == "POST":
                params = await request.post()
                data = base64.b64decode(params["imageBin"])
                ref = next(name for name, content in payloads.items() if data == content)
                res = web.Response(status=302, headers={"Location": "/images/search?insightsToken=" + ref})
                res.set_cookie("test", ref)
                return res
            if "insightsToken" in request.query:
                ref = request.query["insightsToken"]
                if token != ref:
                    return web.Response(status=400)
                return web.Response(status=302, headers={"Location": f"/search?bcid={ref}&q={ref}"})
            if request.path == "/search":
                ref = request.query["bcid"]
                if token != ref:
                    return web.Response(status=400)
                content = card(f"https://example.org/{ref}", ref)
                return web.Response(text=f'<section id="mmwebvsi">{content}</section>')
            if request.query["q"].endswith("/stall"):
                started.set()
                await resume.wait()
            return web.Response(body=gzip.compress(b"x" * 200_000), headers={"Content-Encoding": "gzip"})

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", serve)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        self.addAsyncCleanup(server.close)
        original = requests.AsyncSession.request

        async def local_request(session, method, url, **kwargs):
            parts = urlsplit(url)
            self.assertEqual((parts.scheme, parts.netloc), ("https", "www.bing.com"))
            self.assertFalse(kwargs["allow_redirects"])
            return await original(session, method, str(server.make_url(parts.path + "?" + parts.query)), **kwargs)

        engine = BingVisualEngine()
        self.addAsyncCleanup(engine.aclose)
        with (
            patch.object(requests.AsyncSession, "request", new=local_request),
            patch.object(bing, "_MAX_PAGE_BYTES", 4096),
            patch.dict(sys.modules, {"playwright": None, "playwright.async_api": None}),
        ):
            trace = []
            await _trace_bing(engine, trace)
            task = asyncio.create_task(engine.search(image_url="https://example.org/stall"))
            try:
                await asyncio.wait_for(started.wait(), 5)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                resume.set()
            overflow = await engine.search(image_url="https://example.org/large")
            self.assertIn("过大", overflow.error)
            results = await asyncio.gather(*(engine.search(image_bytes=img) for img in payloads.values()))
            for key, result in zip(payloads, results, strict=True):
                self.assertEqual([m.url for m in result.matches], ["https://example.org/" + key], result.error)
                self.assertEqual(result.tags, [key])
            self.assertFalse(engine._client.cookies)
            self.assertEqual(requests_seen.count(("/images/search", None)), 4)
            self.assertEqual(len(requests_seen), 8)
            self.assertTrue(any(item["reuse"] for item in trace))
            self.assertTrue(all("status" in item and "tcp_ms" in item and "tls_ms" in item for item in trace))
            self.assertNotIn("star", json.dumps(trace))
