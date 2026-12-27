"""用回环服务运行探针的实际 Tool、下载、识图、缓存与连接跟踪流程。"""

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
import base64
import json
import sys
import tempfile
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer

from plugins.google_search_plugin.pipelines import public_fetch
from plugins.google_search_plugin.search_engines.reverse_image import yandex_visual
from plugins.google_search_plugin.tools import probe_reverse_image

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC")


class ReverseProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_public_link_reuses_connections_and_repeat_never_reaches_network(self):
        requests = []

        async def serve(request):
            requests.append((request.method, request.path, request.query.get("url")))
            if request.path == "/fixture.png":
                return web.Response(body=PNG, content_type="image/png")
            payload = {"initialState": {"cbirSites": {"sites": [{"title": "Test", "url": "https://example.org/"}]}}}
            return web.Response(text=f"<div data-state='{json.dumps(payload)}'></div>")

        app = web.Application()
        app.router.add_get("/fixture.png", serve)
        app.router.add_get("/sites", serve)
        async with TestServer(app, host="127.0.0.1") as server:
            source = f"http://images.example.org:{server.port}/fixture.png"
            args = SimpleNamespace(
                public_file=None, config=None, no_lens=True, engine="yandex", url=source, warm_runs=1,
            )

            async def resolve(target):
                self.assertEqual(target.host, "images.example.org")
                return ["127.0.0.1"]

            output = StringIO()
            with (
                tempfile.TemporaryDirectory() as profile,
                redirect_stdout(output),
                patch.object(public_fetch, "_public_addresses", side_effect=resolve),
                patch.object(yandex_visual, "_YANDEX_SEARCH_URL", str(server.make_url("/sites"))),
                patch.dict(sys.modules, {"playwright": None, "playwright.async_api": None}),
            ):
                self.assertTrue(await probe_reverse_image.measure(args, profile))
        self.assertEqual(requests, [("GET", "/fixture.png", None), ("GET", "/sites", source)] * 2)
        self.assertNotIn(source, output.getvalue())
        cold, warm, repeat = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([row["engine"] for row in (cold, warm, repeat)], ["yandex"] * 3)
        self.assertFalse(cold["cache_hit"] or warm["cache_hit"])
        self.assertTrue(repeat["cache_hit"])
        self.assertFalse(any(repeat["connections"].values()))
        for channel in ("download", "provider"):
            self.assertFalse(cold["connections"][channel][0]["reuse"])
            hit = warm["connections"][channel][0]
            self.assertTrue(hit["reuse"])
            self.assertEqual((hit["dns_ms"], hit["tcp_ms"], hit["tls_ms"]), (0, 0, 0))
