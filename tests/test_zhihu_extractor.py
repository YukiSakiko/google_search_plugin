"""知乎专用请求的 Cookie 边界与公开页面状态解析。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import urlsplit
import asyncio
import gzip
import json
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer
from curl_cffi import CurlOpt, requests
from curl_cffi.curl import CURL_WRITEFUNC_ERROR

from plugins.google_search_plugin.pipelines import zhihu_extractor as zhihu


def page(state, *, quote='"'):
    return (
        f"<body><script type='text/json' id={quote}js-initialData{quote}>"
        + json.dumps({"initialState": state}, ensure_ascii=False).replace("</", "<\\/")
        + "</script></body>"
    ).encode()


class ZhihuTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.extractor = zhihu.ZhihuExtractor(zhihu_cookies="fixture-only", max_content_length=0)
        self.addAsyncCleanup(self.extractor.aclose)

    async def test_only_supported_targets_reach_cookie_path(self):
        with patch.object(self.extractor, "_request", new_callable=AsyncMock) as request:
            for url in (
                "https://www.zhihu.com/topic/1",
                "https://www.zhihu.com/people/abc",
                "https://www.zhihu.com/question/1/extra",
                "http://user@example.org/question/1",
                "https://www.zhihu.com:9443/question/1",
                "https://www.zhihu.com.evil.example/question/1",
                "https://www.zhihu.com@evil.example/question/1",
                "https://evil.example@www.zhihu.com/question/1",
                "https://www.zhihu.com/path?x=zhihu.com/question/1",
                "ftp://www.zhihu.com/question/1",
            ):
                with self.subTest(url=url):
                    self.assertFalse(self.extractor.can_handle(url))
                    self.assertIsNone(await self.extractor.fetch(url))
            request.assert_not_awaited()
        for cookies in ("", "abc\r\nInjected: true"):
            disabled = zhihu.ZhihuExtractor(zhihu_cookies=cookies)
            self.assertFalse(disabled.can_handle("https://www.zhihu.com/question/1"))

    async def test_http_upgrade_and_redirect_allowlist(self):
        data = page({"entities": {"articles": {"12": {"title": "标题", "content": "<p>正文</p>"}}}})
        request = AsyncMock(side_effect=[(302, "/p/12/", b""), (200, "", data)])
        with patch.object(self.extractor, "_request", request):
            result = await self.extractor.fetch("http://zhuanlan.zhihu.com/p/12?share=token")
        self.assertEqual(result, "标题\n\n正文")
        self.assertEqual(
            [call.args[0] for call in request.await_args_list],
            ["https://zhuanlan.zhihu.com/p/12", "https://zhuanlan.zhihu.com/p/12/"],
        )
        for target in (
            "https://evil.example/",
            "//evil.example/p/12",
            "http://zhuanlan.zhihu.com/p/12",
            "/signin",
            "/p/13",
            "https://evil.zhihu.com/p/12",
            "https://zhuanlan.zhihu.com:8000/p/12",
        ):
            with (
                self.subTest(redirect=target),
                patch.object(self.extractor, "_request", AsyncMock(return_value=(302, target, b""))) as req,
                self.assertLogs(zhihu.logger, "WARNING"),
            ):
                self.assertIsNone(await self.extractor.fetch("https://zhuanlan.zhihu.com/p/12"))
                req.assert_awaited_once()

    async def test_bare_domain_is_normalized_before_cookie_request_and_after_redirect(self):
        data = page({"entities": {"questions": {"42": {"title": "标题", "detail": "<p>说明</p>"}}}})
        request = AsyncMock(side_effect=[(302, "https://zhihu.com/question/42/", b""), (200, "", data)])
        with patch.object(self.extractor, "_request", request):
            result = await self.extractor.fetch("http://zhihu.com/question/42")
        self.assertEqual(result, "标题\n\n说明")
        self.assertEqual(
            [call.args[0] for call in request.await_args_list],
            ["https://www.zhihu.com/question/42", "https://www.zhihu.com/question/42/"],
        )

    async def test_initial_data_decodes_only_the_payload(self):
        class LimitedDecode(bytes):
            def decode(self, *args, **kwargs):
                raise AssertionError("不应解码整份页面")

        data = page({"entities": {"articles": {"1": {"content": "<p>正文</p>"}}}})
        body = LimitedDecode(b" " * 100_000 + data + b"\xff" * 100_000)
        target = zhihu._parse_zhihu_target("https://zhuanlan.zhihu.com/p/1")
        self.assertEqual(self.extractor._parse_page(target, body), "正文")
        self.assertEqual(
            self.extractor._extract_initial_data(data.decode()), self.extractor._extract_initial_data(data)
        )

    async def test_client_disables_auto_redirects_and_caps_post_decompression_bytes(self):
        async def request(url, **kwargs):
            self.assertEqual(url, "https://www.zhihu.com/question/42")
            self.assertFalse(kwargs["allow_redirects"])
            self.assertEqual(kwargs["headers"], {"Cookie": "fixture-only"})
            write = kwargs["content_callback"]
            self.assertEqual(write(b"test"), 4)
            self.assertEqual(write(b"x"), CURL_WRITEFUNC_ERROR)
            return SimpleNamespace(status_code=200, headers={})

        client = SimpleNamespace(get=AsyncMock(side_effect=request), close=AsyncMock())
        with (
            patch.object(zhihu, "_MAX_ZHIHU_BYTES", 4),
            patch("curl_cffi.requests.AsyncSession", return_value=client) as factory,
        ):
            self.assertIsNone(await self.extractor.fetch("http://www.zhihu.com/question/42"))
        self.assertFalse(factory.call_args.kwargs["trust_env"])
        self.assertEqual(factory.call_args.kwargs["curl_options"][CurlOpt.PROXY], "")
        self.assertTrue(factory.call_args.kwargs["discard_cookies"])
        await self.extractor.aclose()
        client.close.assert_awaited_once()
        self.assertIsNone(await self.extractor.fetch("https://www.zhihu.com/question/42"))

    async def test_rejection_and_challenge_do_not_retry(self):
        for response in (
            (403, "", b""),
            (404, "", b""),
            (429, "", b""),
            (410, "", b""),
            (200, "", b'<script id="zh-zse-ck"></script>'),
        ):
            with (
                self.subTest(response=response),
                patch.object(self.extractor, "_request", AsyncMock(return_value=response)) as request,
                self.assertLogs(zhihu.logger, "WARNING"),
            ):
                self.assertIsNone(await self.extractor.fetch("https://www.zhihu.com/question/1"))
                request.assert_awaited_once()

    async def test_cancellation_propagates(self):
        started = asyncio.Event()

        async def block(url):
            started.set()
            await asyncio.Future()

        with patch.object(self.extractor, "_request", side_effect=block):
            task = asyncio.create_task(self.extractor.fetch("https://www.zhihu.com/question/1"))
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_unavailable_answer_falls_through_to_next_id_without_faking_success(self):
        state = {
            "entities": {
                "questions": {"1": {"title": "标题", "detail": "问题说明"}},
                "answers": {"12": {"content": "<p>第二条</p><script>private</script>"}},
            },
            "question": {"answers": {"1": {"ids": [{"target": 11}, "12"]}}},
        }
        with patch.object(self.extractor, "_request", AsyncMock(return_value=(200, "", page(state, quote="'")))):
            self.assertEqual(await self.extractor.fetch("https://zhihu.com/question/1"), "标题\n\n问题说明\n\n第二条")
            self.assertIsNone(await self.extractor.fetch("https://m.zhihu.com/question/1/answer/11"))
            self.assertEqual(await self.extractor.fetch("https://www.zhihu.com/question/1/answer/12"), "标题\n\n第二条")

    async def test_malformed_ssr_is_ignored(self):
        for raw in ("null", "[]", "{}", '{"initialState":null}', "{broken"):
            with self.subTest(raw=raw):
                self.assertIsNone(self.extractor._extract_initial_data(f'<script id="js-initialData">{raw}</script>'))
        state = {"entities": {"answers": {"2": "unexpected"}, "questions": {"1": True}}}
        with patch.object(self.extractor, "_request", AsyncMock(return_value=(200, "", page(state)))):
            self.assertIsNone(await self.extractor.fetch("https://www.zhihu.com/question/1/answer/2"))

    async def test_real_curl_session_can_recover_after_cancellation_and_compressed_overflow(self):
        received = []
        started = asyncio.Event()
        resume = asyncio.Event()

        async def serve(request):
            received.append((request.path, request.headers.get("Cookie")))
            if request.path == "/p/4":
                started.set()
                await resume.wait()
            if request.path == "/p/2":
                return web.Response(status=302, headers={"Location": "/signin"})
            body = page({"entities": {"articles": {"1": {"title": "标题", "content": "<p>正文</p>"}}}})
            if request.path == "/p/3":
                body += b" " * 200_000
            return web.Response(body=gzip.compress(body), headers={"Content-Encoding": "gzip"})

        app = web.Application()
        app.router.add_get("/{path:.*}", serve)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        self.addAsyncCleanup(server.close)
        original_get = requests.AsyncSession.get

        async def local_request(session, url, **kwargs):
            parts = urlsplit(url)
            self.assertEqual((parts.scheme, parts.hostname), ("https", "zhuanlan.zhihu.com"))
            return await original_get(session, str(server.make_url(parts.path)), **kwargs)

        base = "https://zhuanlan.zhihu.com/p/"
        with (
            patch.object(requests.AsyncSession, "get", new=local_request),
            patch.object(zhihu, "_MAX_ZHIHU_BYTES", 4096),
        ):
            first = asyncio.create_task(self.extractor.fetch(base + "4"))
            try:
                await asyncio.wait_for(started.wait(), 3)
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
            finally:
                resume.set()
            self.assertEqual(await self.extractor.fetch(base + "1"), "标题\n\n正文")
            with self.assertLogs(zhihu.logger, "WARNING"):
                self.assertIsNone(await self.extractor.fetch(base + "2"))
                self.assertIsNone(await self.extractor.fetch(base + "3"))
            self.assertEqual(await self.extractor.fetch(base + "1"), "标题\n\n正文")
        self.assertEqual(received, [(f"/p/{index}", "fixture-only") for index in (4, 1, 2, 3, 1)])
