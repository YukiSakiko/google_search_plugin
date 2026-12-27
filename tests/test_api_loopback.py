"""通过真实 SDK 工具入口、连接池和本地 HTTP 服务核对请求报文与降级。"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
import asyncio
import json
import unittest

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from maibot_sdk import PluginContext

from plugins.google_search_plugin.plugin import create_plugin


class ProviderLoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.batches = []
        self.all_active = asyncio.Event()
        app = web.Application()
        app.router.add_post("/{provider}", self.serve)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        self.addAsyncCleanup(server.close)
        endpoints = {
            "https://api.deepseek.com/anthropic/v1/messages": "/deepseek",
            "https://api.exa.ai/search": "/exa",
            "https://api.anysearch.com/v1/search": "/anysearch",
            "https://ydc-index.io/v1/contents": "/contents",
        }
        post = ClientSession.post

        def loopback(session, url, **kwargs):
            # 只替换传输目标。请求仍经 aiohttp 序列化、连接池发送、流式读取并解码。
            return post(session, server.make_url(endpoints[url]), **kwargs)

        self.enterContext(patch.object(ClientSession, "post", loopback))
        self.plugin = create_plugin()
        ctx = PluginContext("fixture.local.providers")
        ctx.component.enable_component = AsyncMock(return_value={"success": True})
        ctx.component.disable_component = AsyncMock(return_value={"success": True})
        self.plugin._set_context(ctx)
        raw = self.plugin.build_default_config()
        raw["search_backend"]["engine_order"] = [{"engine": name} for name in ("DeepSeek", "Exa", "AnySearch")]
        self.params = {"library": "go", "nested": {"values": [1, False, None, {"title": "测试"}]}}
        raw["engines"].update(
            deepseek_enabled=True,
            deepseek_api_keys=["deepseek-fixture"],
            exa_enabled=True,
            exa_api_keys=["exa-fixture"],
            anysearch_enabled=True,
            anysearch_params=json.dumps(self.params),
            you_api_keys=["you-fixture"],
            you_contents_enabled=True,
        )
        self.plugin.set_plugin_config(raw)
        await self.plugin.on_load()
        self.addAsyncCleanup(self.plugin.on_unload)

    async def serve(self, request: web.Request) -> web.Response:
        name = request.match_info["provider"]
        body = await request.json()
        self.requests.append((name, body, request.transport))
        if name == "deepseek":
            error = {"type": "web_search_tool_result_error", "error_code": "private-detail"}
            blocks = [
                {"type": "web_search_tool_result", "content": error},
                {"type": "text", "text": "private-explanation"},
            ]
            return web.json_response({"content": blocks})
        if name == "exa":
            return web.json_response({"error": "private-detail"})
        if name == "contents":
            self.batches.append(body["urls"])
            if len(self.batches) == 3:
                self.all_active.set()
            await asyncio.wait_for(self.all_active.wait(), 3)
            rows = [{"url": url, "markdown": f"body {url}"} for url in body["urls"]]
            return web.Response(text=json.dumps(rows), content_type="text/plain")
        row = {"title": "真实收包", "url": "https://example.org/", "content": f"结果 {body['query']}"}
        return web.json_response({"code": 0, "data": {"results": [row]}})

    async def test_concurrent_sdk_calls_share_one_chain_and_only_cache_the_fallback_answer(self):
        with self.assertLogs("plugins.google_search_plugin", level="WARNING") as logs:
            answers = await asyncio.gather(*(self.plugin.handle_web_search(question="first") for _ in range(10)))
            answers.append(await self.plugin.handle_web_search(question="first"))
            self.assertEqual(len(self.requests), 3)
            self.assertEqual([name for name, _, _ in self.requests], ["deepseek", "exa", "anysearch"])
            self.assertEqual(self.requests[-1][1]["params"], self.params)
            self.assertEqual(len({conn for _, _, conn in self.requests}), 1)
            for answer in answers:
                self.assertTrue(answer["success"])
                self.assertIn("结果 first", answer["content"])
                self.assertNotIn("private-", answer["content"])
            for query in ("second", "third"):
                answer = await self.plugin.handle_web_search(question=query)
                self.assertIn(f"结果 {query}", answer["content"])
        self.assertEqual([name for name, _, _ in self.requests[3:]], ["deepseek", "exa", "anysearch", "anysearch"])
        self.assertNotIn("private-", "".join(logs.output))
        self.assertNotIn("you_contents", self.plugin._runtime.chain._instances)

    async def test_you_contents_uses_three_concurrent_real_requests(self):
        urls = [f"https://example.org/{index}" for index in range(25)]
        client = self.plugin._runtime.chain.get_optional_engine("you_contents")
        output = await asyncio.wait_for(client.fetch_contents([*urls, *urls]), 5)
        self.assertEqual(sorted(map(len, self.batches)), [5, 10, 10])
        self.assertEqual(list(output), urls)
        self.assertEqual(output[urls[-1]], f"body {urls[-1]}")
