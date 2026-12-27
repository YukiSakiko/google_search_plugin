"""公网下载在受控 HTTP 服务上跑真实套接字和压缩流，不依赖外部网络。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import asyncio
import gzip
import socket
import tracemalloc
import unittest

from aiohttp import TraceConfig, web
from aiohttp.test_utils import TestServer
from yarl import URL

from plugins.google_search_plugin.pipelines import public_fetch as public


class AddressTests(unittest.IsolatedAsyncioTestCase):
    async def test_third_party_contents_only_receives_public_addresses(self):
        for url in ("javascript:alert(1)", "http://127.0.0.1/private", "https://user@host/"):
            self.assertFalse(await public.is_public_destination(url))
        records = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("1.1.1.1", 443))]
        with patch.object(asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=records)):
            self.assertTrue(await public.is_public_destination("https://example.org/"))
            records.append((socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 443)))
            self.assertFalse(await public.is_public_destination("https://example.org/"))

    async def test_literal_addresses_blocked_before_connecting_even_with_proxy(self):
        for host in (
            "127.0.0.1",
            "127.1",
            "2130706433",
            "0177.0.0.1",
            "10.0.0.1",
            "169.254.169.254",
            "192.168.1.1",
            "198.18.0.1",
            "224.0.0.1",
            "[::1]",
            "[::ffff:7f00:1]",
            "[2002:7f00:1::]",
            "[2001:db8::1]",
            "localhost",
            "sub.localhost",
            "user:pass@example.org",
        ):
            for proxy in (None, "http://fixture.invalid"):
                with self.subTest(host=host, proxy=proxy), patch.object(public.aiohttp, "ClientSession") as factory:
                    with self.assertRaises(public.PublicFetchError):
                        await public.fetch_public_resource(f"http://{host}/", proxy=proxy, timeout=1, max_bytes=512)
                    factory.return_value.__aenter__.return_value.get.assert_not_called()

    async def test_resolver_keeps_only_verified_dual_stack_records_and_rejects_mixed_answers(self):
        records = [
            (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("2606:4700:4700::1111", 443, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("1.1.1.1", 443)),
        ]
        resolver = public._PublicResolver()
        with patch.object(asyncio.get_running_loop(), "getaddrinfo", AsyncMock(return_value=records)) as dns:
            result = await resolver.resolve("example.com", 443)
            self.assertEqual([record["host"] for record in result], ["2606:4700:4700::1111", "1.1.1.1"])
            self.assertEqual([record["family"] for record in result], [socket.AF_INET6, socket.AF_INET])
            self.assertTrue(all(record["flags"] & socket.AI_NUMERICHOST for record in result))
            records.append((socket.AF_INET, socket.SOCK_STREAM, 0, "", ("169.254.169.254", 443)))
            with self.assertRaisesRegex(public.PublicFetchError, "不是公网"):
                await resolver.resolve("example.com", 443)
            self.assertEqual(dns.await_count, 2)

    async def test_unsupported_mime_rejected_without_body_read(self):
        for mime in ("video/mp4", "application/pdf", "application/octet-stream"):
            response = MagicMock(status=200, content_type=mime)
            with self.subTest(mime=mime), patch.object(public.aiohttp, "ClientSession") as factory:
                session = MagicMock()
                factory.return_value.__aenter__.return_value = session
                session.get.return_value.__aenter__.return_value = response
                with self.assertRaisesRegex(public.PublicFetchError, "类型"):
                    await public.fetch_public_resource(
                        "https://example.com/", proxy=None, timeout=1, max_bytes=256, allowed_types=public.HTML_TYPES
                    )
                response.content.iter_chunked.assert_not_called()
                self.assertFalse(factory.call_args.kwargs["auto_decompress"])
                self.assertFalse(factory.call_args.kwargs["trust_env"])

    async def test_image_headers_checked_across_chunks_with_early_abort(self):
        async def invalid():
            yield b"<!doctype ht"
            self.fail("should not consume the next block")

        async def valid():
            yield b"\x89PN"
            yield b"G\r\n\x1a\n" + b"x" * 60

        response = SimpleNamespace(headers={}, content_length=None, content=MagicMock())
        response.content.iter_chunked.return_value = invalid()
        with self.assertRaisesRegex(public.PublicFetchError, "图片"):
            await public._read_body(response, 256, True)
        response.content.iter_chunked.return_value = valid()
        self.assertTrue((await public._read_body(response, 256, True)).startswith(b"\x89PNG"))

    async def test_compatible_avif_brand_can_span_short_chunks(self):
        body = b"\x00\x00\x00\x14ftypmif1" + bytes(4) + b"avif"

        async def chunks():
            for start in range(0, len(body), 4):
                yield body[start : start + 4]

        response = SimpleNamespace(headers={}, content_length=None, content=MagicMock())
        response.content.iter_chunked.return_value = chunks()
        self.assertEqual(await public._read_body(response, 256, True), body)

    async def test_single_chunk_reused_and_multi_chunk_peak_bounded(self):
        block = b"single"

        async def chunks(count):
            for _ in range(count):
                yield block if count == 1 else b"x" * 65536

        response = SimpleNamespace(headers={}, content_length=None, content=MagicMock())
        response.content.iter_chunked.return_value = chunks(1)
        self.assertIs(await public._read_body(response, 256, False), block)
        response.content.iter_chunked.return_value = chunks(80)
        measuring = not tracemalloc.is_tracing()
        if measuring:
            tracemalloc.start()
        try:
            payload = await public._read_body(response, public.MAX_IMAGE_BYTES, False)
            self.assertEqual(len(payload), 5 * 1024 * 1024)
            if measuring:
                self.assertLess(tracemalloc.get_traced_memory()[1], 11 * 1024 * 1024)
        finally:
            if measuring:
                tracemalloc.stop()

    async def test_real_html_limit_stops_chunked_and_compressed_three_mib(self):
        async def chunks():
            nonlocal count
            for _ in range(48):
                count += 1
                yield bytes(65536)

        async def bomb():
            yield gzip.compress(bytes(3 * 1024 * 1024))
            self.fail("压缩炸弹不应继续读取后续块")

        count = 0
        response = SimpleNamespace(headers={}, content_length=None, content=MagicMock())
        response.content.iter_chunked.return_value = chunks()
        with self.assertRaisesRegex(public.ResponseTooLarge, "过大"):
            await public._read_body(response, public.MAX_HTML_BYTES, False)
        self.assertEqual(count, 33)
        response.headers["Content-Encoding"] = "gzip"
        response.content.iter_chunked.return_value = bomb()
        with self.assertRaisesRegex(public.ResponseTooLarge, "解压后"):
            await public._read_body(response, public.MAX_HTML_BYTES, False)

    async def test_tiny_chunks_are_coalesced_without_reordering_or_large_join_tables(self):
        async def chunks():
            yield b"begin"
            for _ in range(32_768):
                yield b"x"
            yield b"y" * 65536
            yield b"end"

        response = SimpleNamespace(headers={}, content_length=None, content=MagicMock())
        response.content.iter_chunked.return_value = chunks()
        measuring = not tracemalloc.is_tracing()
        if measuring:
            tracemalloc.start()
        try:
            data = await public._read_body(response, public.MAX_HTML_BYTES, False)
            if measuring:
                self.assertLess(tracemalloc.get_traced_memory()[1], 1024 * 1024)
        finally:
            if measuring:
                tracemalloc.stop()
        self.assertEqual(data, b"begin" + b"x" * 32_768 + b"y" * 65536 + b"end")


class DownloadIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = web.Application()
        self.received = []
        self.raw_paths = []
        app.router.add_get("/{path}", self.serve)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.origin = f"http://fixture.invalid:{server.port}"
        self.pool = public.PublicFetchPool()
        self.addAsyncCleanup(self.pool.aclose)

        async def fixture_dns(url: URL):
            # 只为本进程的测试域名提供本地地址，后续重定向仍走生产入口和公网检查。
            self.assertEqual(url.raw_host, "fixture.invalid")
            self.assertEqual(url.port, server.port)
            return ["127.0.0.1"]

        self.dns = self.enterContext(patch.object(public, "_public_addresses", side_effect=fixture_dns))

    async def serve(self, request):
        self.received.append((request.path, request.headers, request.transport))
        self.raw_paths.append(request.raw_path)
        if request.path == "/image-redirect":
            raise web.HTTPFound("/image")
        if request.path == "/image":
            headers = {
                "ETag": '"image-42"',
                "Last-Modified": "Mon, 01 Jan 2024 00:00:00 GMT",
                "Cache-Control": "max-age=30",
            }
            if request.headers.get("If-None-Match") == headers["ETag"]:
                return web.Response(status=304, headers=headers)
            return web.Response(body=b"\x89PNG\r\n\x1a\n" + bytes(16), headers=headers)
        if request.path == "/not-modified":
            return web.Response(status=304)
        if request.path == "/signed-redirect":
            return web.Response(status=302, headers={"Location": "/signed%2Ddoc?a=%2F%26%3D%2B%23%3F"})
        if request.path == "/redirect":
            raise web.HTTPFound("/body", headers={"Set-Cookie": "secret=private"})
        if request.path == "/private":
            raise web.HTTPFound("http://10.0.0.1/internal")
        if request.path == "/loop":
            raise web.HTTPFound("/loop")
        if request.path == "/large":
            response = web.StreamResponse(headers={"Content-Type": "text/html"})
            await response.prepare(request)
            await response.write(b"0" * 2000)
            return response
        text = ("正文" * (10000 if request.path == "/bomb" else 50)).encode()
        return web.Response(
            body=gzip.compress(text), headers={"Content-Type": "text/html; charset=utf-8", "Content-Encoding": "gzip"}
        )

    async def download(self, path):
        return await public.fetch_public_resource(
            self.origin + path,
            proxy=None,
            timeout=3,
            max_bytes=1024,
            allowed_types=public.HTML_TYPES,
            pool=self.pool,
        )

    async def test_redirect_preserves_host_reuses_conn_and_never_replays_cookie(self):
        resource = await self.download("/redirect")
        self.assertEqual(resource.body.decode(), "正文" * 50)
        self.assertEqual(resource.charset, "utf-8")
        self.assertEqual(resource.content_type, "text/html")
        self.assertEqual([row[0] for row in self.received], ["/redirect", "/body"])
        self.assertNotIn("Cookie", self.received[1][1])
        self.assertNotIn("Authorization", self.received[1][1])
        self.assertEqual(self.received[1][1]["Host"], self.origin.split("//")[1])
        self.assertIs(self.received[0][2], self.received[1][2])
        self.assertEqual(self.dns.await_count, 1)

    async def test_validators_only_apply_to_original_image_and_304_needs_condition(self):
        async def download(path, **kwargs):
            return await public.fetch_public_resource(
                self.origin + path,
                proxy=None,
                timeout=3,
                max_bytes=1024,
                image_only=True,
                user_agent="fixture-agent",
                pool=self.pool,
                **kwargs,
            )

        resource = await download("/image")
        self.assertEqual(resource.etag, '"image-42"')
        self.assertEqual(resource.cache_control, "max-age=30")
        self.assertEqual(self.received[-1][1]["User-Agent"], "fixture-agent")
        for path in ("/image", "/image-redirect"):
            result = await download(path, etag=resource.etag, last_modified=resource.last_modified)
            self.assertEqual(result.not_modified, path == "/image")
            if result.not_modified:
                self.assertEqual(result.body, b"")
                self.assertEqual(self.received[-1][1]["If-Modified-Since"], resource.last_modified)
            else:
                self.assertEqual(result.body, resource.body)
                self.assertEqual((result.etag, result.last_modified), ("", ""))
                self.assertNotIn("If-None-Match", self.received[-1][1])
                self.assertNotIn("If-Modified-Since", self.received[-1][1])
        with self.assertRaisesRegex(public.PublicFetchError, "304"):
            await download("/not-modified", etag="*", last_modified="x\r\nCookie: sensitive")
        self.assertNotIn("Cookie", self.received[-1][1])
        with (
            patch.object(public, "_read_body", side_effect=AssertionError("应在读正文前拒绝")),
            self.assertRaisesRegex(public.PublicFetchError, "类型"),
        ):
            await download("/body")

    async def test_happy_eyeballs_with_stalled_ipv6_and_real_ipv4_trace(self):
        loop = asyncio.get_running_loop()
        original = loop.sock_connect
        attempted = []

        async def connect(sock, address):
            attempted.append(address[0])
            if sock.family == socket.AF_INET6:
                await asyncio.sleep(30)
            else:
                await original(sock, address)

        trace = TraceConfig()
        on_start = AsyncMock()
        trace.on_request_start.append(on_start)
        self.pool = public.PublicFetchPool(strict_proxy_pinning=False, trace_configs=[trace])
        self.addAsyncCleanup(self.pool.aclose)
        self.dns.side_effect = None
        self.dns.return_value = ["::1", "127.0.0.1"]
        with patch.object(loop, "sock_connect", new=connect):
            result = await asyncio.wait_for(self.download("/body"), timeout=0.5)
        self.assertTrue(result.body)
        self.assertEqual(attempted, ["::1", "127.0.0.1"])
        self.dns.assert_awaited_once()
        on_start.assert_awaited_once()

    async def test_signed_paths_and_query_strings_are_not_requoted_on_download_or_redirect(self):
        signed = "/signed%2Ddoc?a=%2F%26%3D%2B%23%3F"
        await self.download(signed)
        await self.download("/signed-redirect")
        self.assertEqual(self.raw_paths, [signed, "/signed-redirect", signed])

    async def test_redirect_to_local_network_and_redirect_loop_stopped(self):
        with self.assertRaisesRegex(public.PublicFetchError, "不是公网"):
            await self.download("/private")
        self.assertEqual(len(self.received), 1)
        with self.assertRaisesRegex(public.PublicFetchError, "次数"):
            await self.download("/loop")
        self.assertEqual(len(self.received), 7)

    async def test_bounds_chunked_and_decompressed_body(self):
        for path in ("/large", "/bomb"):
            with self.subTest(path=path), self.assertRaisesRegex(public.PublicFetchError, "过大"):
                await self.download(path)

    async def test_pool_refuses_requests_after_close(self):
        trace = TraceConfig()
        on_start = AsyncMock()
        trace.on_request_start.append(on_start)
        self.pool.add_trace(trace)
        await self.download("/body")
        on_start.assert_awaited_once()
        with self.assertRaises(RuntimeError):
            self.pool.add_trace(TraceConfig())
        session = self.pool.session()
        await self.pool.aclose()
        self.assertTrue(session.closed)
        with self.assertRaises(RuntimeError):
            self.pool.add_trace(TraceConfig())
        with self.assertRaises(RuntimeError):
            await self.download("/body")
