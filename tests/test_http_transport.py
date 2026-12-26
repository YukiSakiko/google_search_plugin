import gzip
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from plugins.google_search_plugin.core.http import HttpTransport, ResponseTooLarge, read_limited, session_scope


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.connections = []

        async def serve(request):
            self.connections.append(request.transport)
            self.assertNotIn("Cookie", request.headers)
            self.assertNotIn("Authorization", request.headers)
            response = web.Response(body=b"ok")
            response.set_cookie("not-shared", "cookie")
            return response

        async def streamed(request):
            response = web.StreamResponse(headers={"Content-Encoding": "gzip"})
            await response.prepare(request)
            data = gzip.compress(b"A" * 100_000)
            await response.write(data[:5])
            await response.write(data[5:])
            return response

        app = web.Application()
        app.add_routes([web.get("/", serve), web.get("/stream", streamed)])
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)

    async def test_reuses_connection_without_cookies_or_env_then_closes(self):
        transport = HttpTransport()
        self.addAsyncCleanup(transport.aclose)
        trace = aiohttp.TraceConfig()
        statuses = []

        async def record(_session, _ctx, params):
            statuses.append(params.response.status)

        trace.on_request_end.append(record)
        transport.add_trace(trace)
        with patch.dict("os.environ", HTTP_PROXY="http://127.0.0.1:1", NO_PROXY=""):
            for _ in range(2):
                async with session_scope(transport) as session:
                    self.assertFalse(session.trust_env)
                    self.assertIsInstance(session.cookie_jar, aiohttp.DummyCookieJar)
                    async with session.get(self.server.make_url("/")) as response:
                        self.assertEqual(await read_limited(response, 2), b"ok")
        self.assertIs(self.connections[0], self.connections[1])
        self.assertEqual(statuses, [200, 200])
        with self.assertRaises(RuntimeError):
            transport.add_trace(trace)
        await transport.aclose()
        self.assertTrue(session.closed)
        with self.assertRaises(RuntimeError):
            transport.session()

    async def test_checks_advertised_and_decoded_length_and_closes_temporary_session(self):
        async with session_scope() as session:
            async with session.get(self.server.make_url("/")) as response:
                with self.assertRaises(ResponseTooLarge):
                    await read_limited(response, 1)
            async with session.get(self.server.make_url("/stream")) as response:
                self.assertIsNone(response.content_length)
                with self.assertRaises(ResponseTooLarge):
                    await read_limited(response, 1024)
            async with session.get(self.server.make_url("/stream")) as response:
                self.assertEqual(await read_limited(response, 100_000), b"A" * 100_000)
        self.assertTrue(session.closed)
