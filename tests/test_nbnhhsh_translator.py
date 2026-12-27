import asyncio
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer

from plugins.google_search_plugin.config import TranslationSection
from plugins.google_search_plugin.core.http import HttpTransport
from plugins.google_search_plugin.translators import NbnhhshTranslator, TranslatorAPIError


class TranslatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.replies = []
        self.requests = []

        async def handle(request):
            self.requests.append(await request.json())
            status, payload = self.replies.pop(0)
            return web.json_response(payload, status=status)

        app = web.Application()
        app.router.add_post("/guess", handle)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        self.transport = HttpTransport()
        self.addAsyncCleanup(self.transport.aclose)
        self.translator = NbnhhshTranslator({"api_url": str(self.server.make_url("/guess"))}, transport=self.transport)
        self.addAsyncCleanup(self.translator.aclose)

    async def test_concurrent_variants_share_one_call_and_result_lists_are_private(self):
        self.replies.append((200, [{"name": "yyds", "trans": ["永远的神", "永远的神", ""]}]))
        results = await asyncio.gather(*(self.translator.translate(q) for q in ["YYDS", " yyds "] * 5))
        self.assertEqual(self.requests, [{"text": "yyds"}])
        self.assertEqual(results[0].query, "YYDS")
        results[0].translations.clear()
        again = await self.translator.translate("yyds")
        self.assertTrue(again.cached)
        self.assertEqual(again.translations, ["永远的神"])

    async def test_retry_only_transient_and_do_not_poison_cache(self):
        self.replies.extend([(429, {}), (503, {}), (200, [{"trans": ["成功"]}])])
        self.assertEqual((await self.translator.translate("a")).translations, ["成功"])
        self.assertEqual(len(self.requests), 3)
        self.replies.extend([(400, {}), (200, {"bad": "response"}), (200, [{"trans": ["恢复"]}])])
        for count in (4, 5):
            with self.assertRaises(TranslatorAPIError):
                await self.translator.translate("b")
            self.assertEqual(len(self.requests), count)
        self.assertEqual((await self.translator.translate("b")).translations, ["恢复"])

    async def test_no_match_is_not_an_api_outage(self):
        self.replies.extend([(200, []), (200, [{"name": "abc", "inputting": ["guess"]}])])
        with self.assertNoLogs("plugins.google_search_plugin.translators", level="WARNING"):
            for term in ("zzz", "abc"):
                result = await self.translator.translate(term)
                self.assertEqual(result.translations, [])
                self.assertTrue((await self.translator.translate(term)).cached)
        self.assertEqual(len(self.requests), 2)

    async def test_failed_rows_and_malformed_empty_rows_do_not_poison_the_cache(self):
        for index, row in enumerate(
            (
                {"name": "abc", "error": "unavailable"},
                {"name": "abc", "success": False, "trans": ["错误"]},
                {"name": False},
                {"name": "  "},
                {"trans": None},
            )
        ):
            with self.subTest(row=row):
                term = f"term{index}"
                self.replies.extend([(200, [row]), (200, [{"name": term, "trans": ["恢复"]}])])
                with self.assertRaises(TranslatorAPIError):
                    await self.translator.translate(term)
                result = await self.translator.translate(term)
                self.assertFalse(result.cached)
                self.assertEqual(result.translations, ["恢复"])
        self.assertEqual(len(self.requests), 10)

    async def test_only_listed_statuses_retry_and_failed_calls_leave_no_cache_entries(self):
        for status in (501, 505, 508, 599):
            with self.subTest(status=status):
                term = str(status)
                self.replies.extend([(status, {}), (200, [{"name": term, "trans": ["恢复"]}])])
                with self.assertRaisesRegex(TranslatorAPIError, str(status)):
                    await self.translator.translate(term)
                result = await self.translator.translate(term)
                self.assertEqual(result.translations, ["恢复"])
                self.assertFalse(result.cached)
        self.assertEqual(len(self.requests), 8)
        for status in (500, 502, 504):
            with self.subTest(status=status):
                self.replies.extend([(status, {}), (200, [])])
                self.assertEqual((await self.translator.translate(str(status))).translations, [])
        self.assertEqual(len(self.requests), 14)

    async def test_translation_section_and_explicit_proxy_reach_the_http_client(self):
        config = TranslationSection(timeout_seconds=7, max_retries=1)
        proxy = str(self.server.make_url("/")).rstrip("/")
        client = NbnhhshTranslator(config, transport=self.transport, proxy=proxy)
        self.addAsyncCleanup(client.aclose)
        self.assertEqual(client.timeout, 7)
        self.assertEqual(client.max_retries, 1)
        client.api_url = "http://example.invalid/guess"
        self.replies.append((200, [{"trans": ["代理"]}]))
        self.assertEqual((await client.translate("ABC")).translations, ["代理"])
        self.assertEqual(self.requests, [{"text": "abc"}])

    async def test_invalid_inputs_and_retry_ceiling(self):
        with self.assertRaises(ValueError):
            await self.translator.translate("z" * 65)
        self.assertEqual((await self.translator.translate("  ")).translations, [])
        self.assertEqual(self.requests, [])
        self.translator.max_retries = 1
        self.replies.append((503, {}))
        with self.assertRaises(TranslatorAPIError):
            await self.translator.translate("retry")
        self.assertEqual(len(self.requests), 1)
