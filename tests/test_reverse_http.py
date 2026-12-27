from types import SimpleNamespace
from unittest.mock import MagicMock
import asyncio
import json
import unittest

from provider_http import response_context

from plugins.google_search_plugin.search_engines.reverse_image import YandexVisualEngine

_PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)


def client(*responses):
    request = MagicMock(side_effect=responses)
    return SimpleNamespace(session=lambda: SimpleNamespace(request=request)), request


class ReverseHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_yandex_upload_and_sites_share_one_client_and_are_bounded(self):
        data = {"initialState": {"cbirSites": {"sites": [{"title": "Example", "url": "https://example.org/"}]}}}
        upload = response_context({"blocks": [{"params": {"cbirId": "test-id"}}]})
        sites = response_context(raw=f"<div data-state='{json.dumps(data)}'></div>")
        transport, request = client(upload, sites)
        engine = YandexVisualEngine(language="en-US", transport=transport, proxy="https://proxy.example")
        result = await engine.search(image_bytes=_PNG)
        self.assertEqual(result.matches[0].title, "Example")
        first, second = request.call_args_list
        self.assertEqual(first.args[0], "POST")
        self.assertTrue(first.kwargs["data"].is_multipart)
        self.assertNotIn("zh", first.kwargs["headers"]["Accept-Language"])
        self.assertEqual(second.args[0], "GET")
        self.assertEqual(second.kwargs["params"]["cbir_id"], "test-id")
        for call in (first, second):
            self.assertFalse(call.kwargs["allow_redirects"])
            self.assertEqual(call.kwargs["proxy"], "https://proxy.example")
        upload.__aexit__.assert_awaited_once()
        sites.__aexit__.assert_awaited_once()

    async def test_captcha_short_circuits_repeated_queries(self):
        for response in (
            response_context(raw="<title>SmartCaptcha</title>"),
            response_context(status=429),
        ):
            with self.subTest(response=response):
                transport, request = client(response)
                engine = YandexVisualEngine(transport=transport)
                for _ in range(2):
                    output = await engine.search(image_bytes=_PNG)
                    self.assertTrue(output.captcha_triggered)
                response.__aexit__.assert_awaited_once()
                request.assert_called_once()

    async def test_network_errors_are_redacted_and_non_images_are_not_sent(self):
        transport, request = client(OSError("http://name:secret@proxy.example"))
        engine = YandexVisualEngine(transport=transport)
        self.assertTrue((await engine.search(image_bytes=b"html")).error)
        request.assert_not_called()
        with self.assertLogs(level="WARNING") as logs:
            result = await engine.search(image_bytes=_PNG)
        self.assertNotIn("secret", result.error + str(logs.output))
        self.assertTrue(result.error)

    async def test_oversized_response_stops_before_parsing(self):
        transport, request = client(response_context(raw=b"x" * 300_000))
        result = await YandexVisualEngine(transport=transport).search(image_bytes=_PNG)
        self.assertIn("过大", result.error)
        request.assert_called_once()

    async def test_cancelled_upload_closes_response_immediately(self):
        started = asyncio.Event()

        async def reader():
            started.set()
            await asyncio.Future()

        upload = response_context(reader=reader)
        transport, request = client(upload)
        task = asyncio.create_task(YandexVisualEngine(transport=transport).search(image_bytes=_PNG))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        upload.__aexit__.assert_awaited_once()
        request.assert_called_once()
