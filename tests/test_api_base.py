"""跨 JSON 客户端的重试、响应体积、会话与错误传播契约。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import asyncio
import gzip
import json
import unittest

from provider_http import response_context, session_context

from plugins.google_search_plugin.search_engines.api_base import JsonApiEngine, ProviderUnavailable

_ENDPOINT = "https://api.example.com/search"
_LOGGER = "plugins.google_search_plugin.search_engines.api_base"


class ApiRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_rate_limits_and_credentials_cool_down_until_retry_after(self) -> None:
        keys = ["auth", "credit", "access", "busy", "live"]
        engine = JsonApiEngine({"api_keys": keys})
        failures = [response_context(status=code) for code in (401, 402, 403)]
        failures.append(response_context(status=429, headers={"Retry-After": "17"}))
        ctx, session = session_context(*failures, *(response_context({"ok": True}) for _ in range(3)))
        with (
            patch.object(engine, "_iter_api_keys", return_value=keys),
            patch("aiohttp.ClientSession", return_value=ctx),
            patch(f"{_LOGGER}.time", **{"monotonic.return_value": 100}) as clock,
        ):
            for _ in range(2):
                self.assertEqual(await engine._request_json(_ENDPOINT, payload={"q": "text"}), {"ok": True})
            self.assertEqual(session.post.call_count, 6)
            self.assertEqual(engine._key_cooldowns, {"auth": 1900, "credit": 700, "access": 1900, "busy": 117})
            clock.monotonic.return_value = 117
            await engine._request_json(_ENDPOINT, payload={})
        sent = [call.kwargs["headers"]["X-API-Key"] for call in session.post.call_args_list]
        self.assertEqual(sent, [*keys, "live", "busy"])
        for failed in failures:
            failed.__aenter__.return_value.content.iter_chunked.assert_not_called()

    async def test_exhausted_credentials_skip_session_and_never_switch_to_anonymous(self) -> None:
        engine = JsonApiEngine({"api_keys": ["key"]})
        engine.ALLOW_ANONYMOUS = True
        for value, seconds in (("invalid", 60), ("99999", 600), ("0", 1)):
            with self.subTest(value=value):
                ctx, session = session_context(response_context(status=429, headers={"Retry-After": value}))
                engine._key_cooldowns.clear()
                with (
                    patch("aiohttp.ClientSession", return_value=ctx) as factory,
                    patch(f"{_LOGGER}.time", **{"monotonic.return_value": 120}),
                ):
                    self.assertIsNone(await engine._request_json(_ENDPOINT, payload={}))
                    self.assertIsNone(await engine._request_json(_ENDPOINT, payload={}))
                self.assertEqual(engine._key_cooldowns, {"key": 120 + seconds})
                factory.assert_called_once()
                session.post.assert_called_once()

    async def test_transport_reuse_and_bounded_compressed_json(self) -> None:
        data = {"value": "x" * (3 * 1024 * 1024)}
        valid = response_context(raw=gzip.compress(json.dumps(data).encode()), headers={"Content-Encoding": "gzip"})
        bomb = response_context(raw=gzip.compress(b"x" * (4 * 1024 * 1024 + 1)), headers={"Content-Encoding": "gzip"})
        _, session = session_context(valid, bomb)
        transport = MagicMock()
        transport.session.return_value = session
        engine = JsonApiEngine({"api_keys": ["test"], "_transport": transport, "proxy": "http://proxy.example:80"})
        with patch("aiohttp.ClientSession", side_effect=AssertionError("unexpected temporary session")):
            self.assertEqual(await engine._request_json(_ENDPOINT, params={"q": "a"}), data)
            self.assertIsNone(await engine._request_json(_ENDPOINT, params={"q": "b"}))
        self.assertEqual(session.get.call_count, 2)
        session.close.assert_not_called()
        self.assertEqual(session.get.call_args.kwargs["proxy"], "http://proxy.example:80")
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])

    async def test_four_failed_keys_are_skipped_and_exhaustion_does_not_shuffle_again(self) -> None:
        keys = ["dead-1", "dead-2", "dead-3", "dead-4", "live"]
        engine = JsonApiEngine({"api_keys": keys})
        context, session = session_context(
            *(response_context(status=401) for _ in range(4)),
            response_context({"ok": 1}),
            response_context({"ok": 2}),
            response_context(status=403),
        )
        with (
            patch("aiohttp.ClientSession", return_value=context),
            patch.object(engine, "_iter_api_keys", return_value=keys) as shuffle,
        ):
            for index in (1, 2):
                self.assertEqual(await engine._request_json(_ENDPOINT, payload={}), {"ok": index})
            self.assertIsNone(await engine._request_json(_ENDPOINT, payload={}))
            self.assertIsNone(await engine._request_json(_ENDPOINT, payload={}))
        self.assertEqual(shuffle.call_count, 3)
        sent = [call.kwargs["headers"]["X-API-Key"] for call in session.post.call_args_list]
        self.assertEqual(sent, [*keys, "live", "live"])

    async def test_one_deadline_covers_rotation_without_reset(self) -> None:
        started = asyncio.Event()

        async def block() -> str:
            started.set()
            await asyncio.Future()

        ctx, session = session_context(
            response_context(status=401), response_context(reader=block), response_context({})
        )
        engine = JsonApiEngine({"api_keys": ["a", "b", "c"], "timeout": 0.1})
        with (
            patch("aiohttp.ClientSession", return_value=ctx),
            patch("asyncio.timeout", wraps=asyncio.timeout) as timeout,
        ):
            self.assertIsNone(await asyncio.wait_for(engine._request_json(_ENDPOINT, payload={}), 1))
        timeout.assert_called_once_with(0.1)
        self.assertTrue(started.is_set())
        self.assertEqual(session.post.call_count, 2)

    async def test_service_failures_are_distinguishable_from_valid_empty_responses(self) -> None:
        engine = JsonApiEngine({"api_keys": ["a", "b"], "_raise_api_errors": True})
        ctx, session = session_context(
            response_context(status=503), OSError("secret proxy address"), response_context({"results": []})
        )
        with patch("aiohttp.ClientSession", return_value=ctx), self.assertLogs(_LOGGER, level="WARNING") as captured:
            for _ in range(2):
                with self.assertRaises(ProviderUnavailable):
                    await engine._request_json(_ENDPOINT, payload={})
            self.assertEqual(await engine._request_json(_ENDPOINT, payload={}), {"results": []})
        self.assertEqual(session.post.call_count, 3)
        self.assertNotIn("secret proxy address", "\n".join(captured.output))

    async def test_unsafe_credentials_endpoint_is_never_contacted(self) -> None:
        engine = JsonApiEngine({"api_keys": ["test"]})
        with patch("aiohttp.ClientSession", side_effect=AssertionError("unexpected network")):
            for endpoint in ("http://example.com", "https://x@y.com", "https://e.com?a=b", "https://e.com#x"):
                self.assertIsNone(await engine._request_json(endpoint, payload={}))
