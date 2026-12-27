from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import asyncio
import sys
import threading
import unittest

from plugins.google_search_plugin.core.workers import WorkerPool
from plugins.google_search_plugin.search_engines.duckduckgo import DuckDuckGoEngine


class DdgError(Exception):
    pass


class DuckDuckGoTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.factory = MagicMock()
        self.client = self.factory.return_value.__enter__.return_value
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "ddgs": SimpleNamespace(DDGS=self.factory),
                    "ddgs.exceptions": SimpleNamespace(DDGSException=DdgError),
                },
            )
        )
        self.pool = WorkerPool(2)
        self.addCleanup(self.pool.close)

    async def test_both_paths_keep_config_and_pass_proxy_only_to_constructor(self):
        config = {
            "_workers": self.pool,
            "proxy": "http://proxy.invalid:3128",
            "timeout": 7,
            "region": "cn-zh",
            "timelimit": "w",
            "backend": "bing",
            "max_results": 2,
        }
        original = config.copy()
        engine = DuckDuckGoEngine(config)
        self.client.text.return_value = [
            "broken",
            {"href": "javascript:alert(1)"},
            {"href": "https://a.com", "title": " A ", "body": "body "},
            {"href": "https://a.com"},
            {"href": "https://b.com"},
            {"href": "https://c.com"},
        ]
        self.client.images.return_value = [
            {"image": "data:text/"},
            {"image": "https://b.com", "thumbnail": "/unusable"},
            {"image": "https://c.com", "thumbnail": "https://thumb.example"},
        ]
        results = await engine.search("  query  ", 0)
        self.assertEqual([(row.url, row.rank) for row in results], [("https://a.com", 0), ("https://b.com", 1)])
        self.assertEqual((results[0].title, results[0].abstract), ("A", "body"))
        images = await engine.search_images("query", 1)
        self.assertEqual(images, [{"image": "https://b.com", "title": "query", "thumbnail": "https://b.com"}])
        self.assertEqual(config, original)
        self.assertEqual(self.factory.call_count, 2)
        for call in self.factory.call_args_list:
            self.assertEqual(call.kwargs, {"proxy": config["proxy"], "timeout": 7})
        self.client.text.assert_called_once_with(
            "query", max_results=2, region="cn-zh", safesearch="moderate", timelimit="w", backend="bing"
        )
        self.client.images.assert_called_once_with(
            "query", max_results=1, region="cn-zh", safesearch="moderate", timelimit="w"
        )

    async def test_missing_dependency_and_blank_input_do_not_block_other_engines(self):
        with patch.dict(sys.modules, {"ddgs": None}):
            engine = DuckDuckGoEngine({})
            self.assertEqual(await engine.search("q", 1), [])
            self.assertEqual(await engine.search_images("q", 1), [])
        self.assertEqual(await engine.search("  ", 1), [])
        self.factory.assert_not_called()

    async def test_timeout_keeps_default_executor_available(self):
        stop = threading.Event()
        started = threading.Event()

        def worker(*args, **kwargs):
            if threading.current_thread().name.startswith("gsp-worker"):
                started.set()
            stop.wait(3)
            return []

        self.client.text.side_effect = worker
        try:
            engine = DuckDuckGoEngine({"timeout": 0.08, "_workers": self.pool})
            self.assertEqual(await asyncio.wait_for(engine.search("q", 1), 1), [])
            self.assertTrue(started.is_set())
            self.assertEqual(await asyncio.wait_for(asyncio.to_thread(int, "42"), 1), 42)
        finally:
            stop.set()

    async def test_provider_failure_does_not_log_embedded_credentials(self):
        self.client.text.side_effect = DdgError("failed http://safe:private@proxy.invalid")
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(await DuckDuckGoEngine({}).search("q", 1), [])
        self.assertNotIn("private", str(logs.output))
        self.client.text.side_effect = DdgError("No results found")
        self.assertEqual(await DuckDuckGoEngine({"_raise_api_errors": True}).search("q", 1), [])
