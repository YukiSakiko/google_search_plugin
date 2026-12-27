from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import asyncio
import unittest

from maibot_sdk import PluginContext

from plugins.google_search_plugin.pipelines.engine_chain import SearchResponse
from plugins.google_search_plugin.plugin import GoogleSearchPlugin, create_plugin
from plugins.google_search_plugin.search_engines.base import SearchResult


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.plugin = create_plugin()
        self.ctx = PluginContext("fixture.search")
        self.ctx.config.get = AsyncMock(return_value="Bot")
        self.ctx.component.enable_component = AsyncMock(return_value={"success": True})
        self.ctx.component.disable_component = AsyncMock(return_value={"success": True})
        self.plugin._set_context(self.ctx)
        self.raw = self.plugin.build_default_config()
        self.plugin.set_plugin_config(self.raw)
        await self.plugin.on_load()
        self.addAsyncCleanup(self.plugin.on_unload)

    async def update(self):
        self.plugin.set_plugin_config(self.raw)
        await self.plugin.on_config_update("plugin", self.raw, "test")

    async def test_metadata_does_not_initialize_optional_components(self):
        before = set(vars(self.plugin._runtime))
        components = {item["name"]: item for item in self.plugin.get_components()}
        self.assertEqual(
            set(components),
            {"web_search", "image_search", "reverse_image_search", "abbreviation_translate", "google_search_status"},
        )
        self.assertEqual(components["image_search"]["metadata"]["timeout_ms"], 30_000)
        self.assertFalse(components["image_search"]["metadata"]["enabled"])
        self.assertEqual(set(vars(self.plugin._runtime)), before)
        self.assertNotIn("reverse", before)
        self.assertNotIn("images", before)
        self.assertNotIn("translator", before)
        self.assertFalse(self.plugin._runtime.chain._instances)

    async def test_cold_registration_covers_later_timeout_increases(self):
        def timeouts(plugin):
            return {
                item["name"]: item["metadata"]["timeout_ms"]
                for item in plugin.get_components()
                if item["type"] == "TOOL"
            }

        plugin = create_plugin()
        plugin._set_context(self.ctx)
        raw = plugin.build_default_config()
        raw["search_backend"].update(timeout=1, content_timeout=1)
        raw["models"]["llm_timeout_seconds"] = 1
        raw["translation"]["timeout_seconds"] = 1
        raw["reverse_image"].update(google_lens_enabled=False, yandex_enabled=False)
        plugin.set_plugin_config(raw)
        registered = timeouts(plugin)
        self.assertEqual(
            registered,
            {
                "web_search": 720_000,
                "abbreviation_translate": 65_000,
                "reverse_image_search": 60_000,
                "image_search": 30_000,
            },
        )
        await plugin.on_load()
        self.addAsyncCleanup(plugin.on_unload)

        original_timeout = asyncio.timeout_at
        deadlines = []

        def trace_deadline(when):
            limit = original_timeout(when)
            deadlines.append(limit)
            return limit

        async def check_budget(tool, seconds, *, direct_url=False):
            with patch.object(asyncio, "timeout_at", side_effect=trace_deadline):
                start = asyncio.get_running_loop().time()
                async with plugin._tool_runtime(tool, direct_url=direct_url):
                    deadline = deadlines[-1].when()
                    self.assertGreaterEqual(deadline, start + seconds)
                    self.assertLessEqual(deadline, asyncio.get_running_loop().time() + seconds)

        await check_budget("web_search", 17)
        await check_budget("web_search", 15, direct_url=True)
        await check_budget("abbreviation_translate", 4)
        await check_budget("reverse_image_search", 5)

        raw["search_backend"].update(timeout=120, content_timeout=60)
        raw["models"]["llm_timeout_seconds"] = 300
        raw["translation"]["timeout_seconds"] = 60
        raw["reverse_image"].update(google_lens_enabled=True, yandex_enabled=True)
        plugin.set_plugin_config(raw)
        await plugin.on_config_update("self", raw, "test")
        self.assertEqual(timeouts(plugin), registered)
        await check_budget("web_search", 418)
        await check_budget("web_search", 373, direct_url=True)
        await check_budget("abbreviation_translate", 63)
        await check_budget("reverse_image_search", 58)
        await check_budget("image_search", 28)

    async def test_optional_contents_initialization_does_not_block_the_search_pipeline(self):
        self.raw["engines"].update(you_contents_enabled=True, you_api_keys=["fixture"])
        await self.update()
        runtime = self.plugin._runtime
        with patch.object(runtime.chain, "get_engine", side_effect=ImportError("missing")) as build:
            pipeline = runtime.search
            build.assert_not_called()
            self.assertEqual(await runtime.fetcher._fetch_you(["https://example.org"], "you"), {})
            self.assertEqual(await runtime.fetcher._fetch_you(["https://example.org"], "you"), {})
            build.assert_called_once_with("you_contents")
            self.assertIs(pipeline, runtime.search)

    async def test_hot_reload_updates_generation_deadline_and_replaces_public_pool(self):
        from plugins.google_search_plugin.tool_handlers import _tool_budget

        self.raw["engines"].update(deepseek_enabled=True, deepseek_api_keys=["fixture"])
        self.raw["search_backend"].update(engine_order=["deepseek", "bing"], proxy="http://example.org")
        self.raw["models"]["llm_timeout_seconds"] = 70
        await self.update()
        previous = self.plugin._runtime
        self.assertEqual(previous.chain.deepseek.TIMEOUT, 70)
        self.assertEqual(_tool_budget("web_search", previous.config, False), 40 + 70 + 10 + 70 + 15)
        self.raw["models"]["llm_timeout_seconds"] = 80
        self.raw["search_backend"]["strict_proxy_pinning"] = False
        await self.update()
        await self.plugin._retired.join()
        current = self.plugin._runtime
        self.assertEqual(current.chain.deepseek.TIMEOUT, 80)
        self.assertIsNot(current.fetch_pool, previous.fetch_pool)
        self.assertTrue(previous.fetch_pool._closed)
        self.assertFalse(current.fetch_pool.strict_proxy_pinning)

    async def test_tool_deadline_releases_runtime_and_external_cancel_propagates(self):
        runtime = self.plugin._runtime
        entered = asyncio.Event()

        async def blocked(*args, **kwargs):
            entered.set()
            await asyncio.Future()

        runtime.search = SimpleNamespace(run=blocked, aclose=AsyncMock())
        with patch("plugins.google_search_plugin.tool_handlers._tool_budget", return_value=2):
            result = await asyncio.wait_for(self.plugin.handle_web_search("timeout"), 1)
        self.assertFalse(result["success"])
        self.assertIn("超时", result["content"])
        self.assertFalse(runtime._active)
        entered.clear()
        task = asyncio.create_task(self.plugin.handle_web_search("cancel"))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(runtime._active)

    async def test_http_reverse_search_does_not_wait_for_retiring_lens(self):
        self.raw["reverse_image"].update(google_lens_enabled=False, bing_enabled=True)
        await self.update()
        with patch.object(self.plugin._retired, "wait_for_browser", new_callable=AsyncMock) as wait:
            async with self.plugin._tool_runtime("reverse_image_search"):
                wait.assert_not_awaited()

    async def test_reverse_deadline_includes_wait_for_previous_browser(self):
        async def blocked():
            await asyncio.Future()

        with (
            patch.object(self.plugin._retired, "wait_for_browser", side_effect=blocked),
            patch("plugins.google_search_plugin.tool_handlers._tool_budget", return_value=2),
        ):
            result = await asyncio.wait_for(
                self.plugin.handle_reverse_image_search(image_url="https://example.org/test.png"), 1
            )
        self.assertFalse(result["success"])
        self.assertIn("超时", result["content"])
        self.assertNotIn("reverse", vars(self.plugin._runtime))

    async def test_global_config_invalidation_preserves_lens_and_avoids_component_rpc(self):
        runtime = self.plugin._runtime
        runtime.reverse = SimpleNamespace(aclose=AsyncMock())
        self.assertEqual(await runtime.bot_name(), "Bot")
        self.assertEqual(await runtime.bot_name(), "Bot")
        self.assertEqual(self.ctx.config.get.await_count, 1)
        self.ctx.config.get.return_value = "Renamed"
        await self.plugin.on_config_update("global", {}, "test")
        self.assertIs(self.plugin._runtime, runtime)
        self.assertEqual(await runtime.bot_name(), "Renamed")
        self.assertEqual(self.ctx.config.get.await_count, 2)
        runtime.reverse.aclose.assert_not_awaited()
        self.ctx.component.enable_component.assert_not_awaited()
        self.ctx.component.disable_component.assert_not_awaited()

    async def test_delta_reload_reuses_unaffected_resources_and_switches_only_changed_tools(self):
        old = self.plugin._runtime
        old.reverse = SimpleNamespace(aclose=AsyncMock())
        old_search = old.search
        translator = old.translator
        self.raw["models"]["temperature"] = 0.15
        await self.update()
        await self.plugin._retired.join()
        current = self.plugin._runtime
        self.assertIsNot(old_search, current.search)
        self.assertIs(old.reverse, current.reverse)
        self.assertIs(old.chain, current.chain)
        self.assertIs(old.fetcher, current.fetcher)
        self.assertIs(translator, current.translator)
        self.assertIs(old.transport, current.transport)
        self.assertIs(old.workers, current.workers)
        self.assertTrue(old_search._cache._closed)
        self.assertFalse(translator._cache._closed)
        self.raw["search_backend"]["engine_order"] = ["exa"]
        await self.update()
        self.assertIsNot(self.plugin._runtime.chain, current.chain)
        self.assertIs(self.plugin._runtime.reverse, old.reverse)
        old.reverse.aclose.assert_not_awaited()
        self.raw["actions"]["image_search_enabled"] = True
        await self.update()
        await self.update()
        self.ctx.component.enable_component.assert_awaited_once_with("image_search", "tool")
        self.ctx.component.disable_component.assert_not_awaited()

    async def test_fetch_options_only_retire_reverse_if_it_reads_source_pages(self):
        self.raw["engines"].update(you_contents_enabled=True, you_api_keys=["fixture"])
        self.raw["reverse_image"]["fetch_content"] = False
        await self.update()
        previous = self.plugin._runtime.reverse
        previous.aclose = AsyncMock(wraps=previous.aclose)
        self.raw["search_backend"].update(zhihu_cookies="fixture", prefer_tavily_answer=True)
        self.raw["models"]["llm_timeout_seconds"] = 71
        await self.update()
        await self.plugin._retired.join()
        self.assertIs(self.plugin._runtime.reverse, previous)
        previous.aclose.assert_not_awaited()
        self.raw["reverse_image"]["fetch_content"] = True
        await self.update()
        await self.plugin._retired.join()
        previous.aclose.assert_awaited_once()
        active = self.plugin._runtime.reverse
        self.raw["search_backend"]["zhihu_cookies"] = "updated"
        await self.update()
        await self.plugin._retired.join()
        self.assertIsNot(self.plugin._runtime.reverse, active)

    async def test_runner_scope_names_apply_new_order_and_invalidate_only_affected_caches(self):
        self.assertEqual(set(self.plugin.get_config_reload_subscriptions()), {"bot", "model"})
        runtime = self.plugin._runtime
        self.assertEqual(await runtime.bot_name(), "Bot")
        self.ctx.config.get.return_value = "New"
        runtime.url._cache.put((b"url", ""), "old summary")
        await self.plugin.on_config_update("model", {}, "test")
        self.assertIs(self.plugin._runtime, runtime)
        self.assertFalse(runtime.url._cache)
        self.assertEqual(await runtime.bot_name(), "Bot")
        await self.plugin.on_config_update("bot", {}, "test")
        self.assertEqual(await runtime.bot_name(), "New")
        self.raw["search_backend"]["engine_order"] = ["webz", "exa"]
        self.plugin.set_plugin_config(self.raw)
        await self.plugin.on_config_update("self", self.raw, "test")
        self.assertIsNot(self.plugin._runtime.chain, runtime.chain)
        self.assertEqual(self.plugin._runtime.config.search_backend.engine_ids, ["webz", "exa"])

    async def test_failed_build_does_not_close_last_healthy_instance(self):
        old = self.plugin._runtime
        old.reverse = SimpleNamespace(aclose=AsyncMock())
        self.raw["reverse_image"]["enabled"] = False
        with (
            patch.object(self.plugin, "_build_runtime", side_effect=RuntimeError("private-value")),
            self.assertLogs(level="ERROR") as logs,
            self.assertRaises(RuntimeError),
        ):
            await self.update()
        self.assertNotIn("private-value", str(logs.output))
        self.assertIs(old, self.plugin._runtime)
        old.reverse.aclose.assert_not_awaited()
        await self.update()
        await self.plugin._retired.join()
        old.reverse.aclose.assert_awaited_once()
        self.ctx.component.disable_component.assert_awaited_once_with("reverse_image_search", "tool")

    async def test_concurrent_reload_unload_retires_each_resource_once(self):
        old = self.plugin._runtime
        closed, resume = asyncio.Event(), asyncio.Event()

        async def close():
            closed.set()
            await resume.wait()

        old.reverse = SimpleNamespace(aclose=AsyncMock(side_effect=close))
        shared = old.transport.session()
        self.raw["reverse_image"]["enabled"] = False
        first = asyncio.create_task(self.update())
        await asyncio.wait_for(closed.wait(), 2)
        next_runtime = self.plugin._runtime
        next_runtime.reverse = SimpleNamespace(aclose=AsyncMock())
        self.raw["reverse_image"]["enabled"] = True
        second = asyncio.create_task(self.update())
        await asyncio.sleep(0)
        unload = asyncio.create_task(self.plugin.on_unload())
        resume.set()
        await asyncio.wait_for(asyncio.gather(first, second, unload), 2)
        self.assertIsNone(self.plugin._runtime)
        old.reverse.aclose.assert_awaited_once()
        next_runtime.reverse.aclose.assert_awaited_once()
        self.assertTrue(shared.closed)
        await self.update()
        self.assertIsNone(self.plugin._runtime)
        self.assertFalse((await self.plugin.handle_web_search("x"))["success"])

    async def test_unload_drains_request_before_closing_transport(self):
        runtime = self.plugin._runtime
        session = runtime.transport.session()
        started, finish = asyncio.Event(), asyncio.Event()

        async def hold(*args, **kwargs):
            started.set()
            await finish.wait()
            return "done"

        runtime.search = SimpleNamespace(run=hold, aclose=AsyncMock())
        request = asyncio.create_task(self.plugin.handle_web_search("hello"))
        await asyncio.wait_for(started.wait(), 2)
        stop = asyncio.create_task(self.plugin.on_unload())
        await asyncio.sleep(0)
        self.assertFalse(session.closed)
        finish.set()
        self.assertEqual((await request)["content"], "done")
        await stop
        self.assertTrue(session.closed)

    async def test_reload_allows_new_requests_while_old_snapshot_is_draining(self):
        old = self.plugin._runtime
        started, release = asyncio.Event(), asyncio.Event()

        async def respond(question, **kwargs):
            if question == "first":
                started.set()
                await release.wait()
            return question

        old.search = SimpleNamespace(run=respond, aclose=AsyncMock())
        first = asyncio.create_task(self.plugin.handle_web_search("first"))
        await asyncio.wait_for(started.wait(), 1)
        try:
            self.raw["translation"]["max_retries"] = 2
            await asyncio.wait_for(self.update(), 1)
            self.assertIs(self.plugin._runtime.search, old.search)
            second = await asyncio.wait_for(self.plugin.handle_web_search("second"), 1)
            self.assertEqual(second["content"], "second")
            self.raw["models"]["temperature"] = 0.2
            await asyncio.wait_for(self.update(), 1)
            old.search.aclose.assert_not_awaited()
        finally:
            release.set()
        self.assertEqual((await first)["content"], "first")
        await self.plugin._retired.join()
        old.search.aclose.assert_awaited_once()

    async def test_cancelled_optional_cleanup_does_not_skip_network_pools(self):
        runtime = self.plugin._runtime
        runtime.reverse = SimpleNamespace(aclose=AsyncMock(side_effect=asyncio.CancelledError()))
        session = runtime.transport.session()
        public = runtime.fetch_pool.session()
        with self.assertLogs(level="WARNING"):
            await self.plugin.on_unload()
        self.assertTrue(session.closed)
        self.assertTrue(public.closed)

    async def test_runner_cancels_background_retirement_before_unload(self):
        old = self.plugin._runtime
        entered = asyncio.Event()

        async def slow():
            entered.set()
            await asyncio.Future()

        old.reverse = SimpleNamespace(aclose=AsyncMock(side_effect=slow))
        self.raw["reverse_image"]["enabled"] = False
        await self.update()
        await asyncio.wait_for(entered.wait(), 1)
        task = self.plugin._retired._task
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        old.reverse.aclose.side_effect = None
        await asyncio.wait_for(self.plugin.on_unload(), 1)
        self.assertEqual(old.reverse.aclose.await_count, 2)
        self.assertFalse(self.plugin._retired._queue)

    async def test_direct_web_search_never_fetches_bot_name_and_sensitive_urls_are_not_forwarded(self):
        runtime = self.plugin._runtime
        runtime.chain.search_with_fallback = AsyncMock(
            return_value=SearchResponse([SearchResult("Title", "https://example.org/", "snippet")], "exa")
        )
        with patch("plugins.google_search_plugin.pipelines.llm_runner.LLMRunner.generate") as llm:
            first = await self.plugin.handle_web_search(query="abc")
            second = await self.plugin.handle_web_search(question="abc")
        self.assertEqual(first, second)
        self.assertIn("snippet", first["content"])
        for bad in ("file:///etc/hosts", "https://user:private@example.com", "http://example.com:bad"):
            response = await self.plugin.handle_web_search(bad)
            self.assertFalse(response["success"])
            self.assertNotIn("private", str(response))
        runtime.chain.search_with_fallback.assert_awaited_once()
        llm.assert_not_called()
        self.ctx.config.get.assert_not_awaited()

    async def test_invalid_arguments_and_provider_errors_are_sanitized(self):
        runtime = self.plugin._runtime
        runtime.translator = SimpleNamespace(
            translate=AsyncMock(side_effect=RuntimeError("token-secret")), aclose=AsyncMock()
        )
        for bad in ("bad", 0, True, -1, 1.5):
            result = await self.plugin.handle_abbreviation_translate("abc", max_results=bad)
            self.assertFalse(result["success"])
        runtime.translator.translate.assert_not_awaited()
        with self.assertLogs(level="WARNING") as logs:
            result = await self.plugin.handle_abbreviation_translate("abc")
        self.assertFalse(result["success"])
        self.assertNotIn("token-secret", str(result) + str(logs.output))
        for arguments in ({"image_index": False}, {"index": True}, {"index": 1.5}):
            result = await self.plugin.handle_reverse_image_search(msg_id="1", stream_id="s", **arguments)
            self.assertFalse(result["success"])
        self.assertNotIn("reverse", vars(runtime))

    async def test_component_refusal_is_retried_on_next_update(self):
        self.raw["translation"]["enabled"] = False
        toggle = self.ctx.component.disable_component
        toggle.side_effect = [False, {"success": True}]
        await self.update()
        await self.update()
        await self.update()
        self.assertEqual(toggle.await_count, 2)

    def test_config_schema_is_separate_from_runtime_fields(self):
        config = deepcopy(self.plugin.get_plugin_config_data())
        self.assertEqual(self.plugin._runtime.config.model_dump(), config)
        self.assertIsInstance(self.plugin, GoogleSearchPlugin)
