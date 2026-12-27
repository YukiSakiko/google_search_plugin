"""直返探针走插件的真实生命周期和工具入口，仅替换 aiohttp 的出站请求。"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch
import argparse
import json
import unittest

from provider_http import response_context

from plugins.google_search_plugin.tools.probe_search_apis import probe


def _options(**overrides) -> argparse.Namespace:
    args = {
        "query": "fixture query",
        "search_type": "auto",
        "engine_options": "{}",
        "num_results": 1,
        "timeout": 10,
        "check_cache": True,
        "proxy": "http://localhost:1234",
    }
    return argparse.Namespace(**{**args, **overrides})


class ProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_probe_records_one_status_no_credentials_and_a_cache_hit(self) -> None:
        row = {"title": "sensitive title", "url": "https://example.com/?token=secret", "snippet": "private body"}
        article = {**row, "published_at": "2026-12-01T09:30:00+08:00"}
        payloads = {
            "anysearch": {"code": 0, "data": {"results": [row]}},
            "exa": {"results": [{**row, "highlights": [row["snippet"]]}]},
            "keenable": {"results": [row]},
            "webz": {"results": [{"article": article, "chunk": {"text": row["snippet"]}}]},
        }
        sessions = []

        async def request(session, method, _url, **kwargs):
            self.assertEqual(method, "POST")
            self.assertEqual(kwargs["proxy"], "http://localhost:1234")
            sessions.append(session)
            response = response_context(body).__aenter__.return_value
            response.__aenter__.return_value = response
            for trace in session.trace_configs:
                await trace.on_request_end.send(session, None, SimpleNamespace(response=response))
            return response

        for provider, body in payloads.items():
            with (
                self.subTest(provider=provider),
                patch("aiohttp.ClientSession._request", request),
            ):
                report = await probe(provider, "fixture-key", _options())
                self.assertTrue(report["success"], report)
                self.assertTrue(report["cache_hit"])
                self.assertEqual(report["requests"], [{"status": 200}])
                self.assertEqual(report["result_count"], 1)
                self.assertEqual(report["dated_results"], int(provider == "webz"))
                self.assertEqual(report["local_crawl_calls"], 0)
                self.assertEqual(report["local_llm_calls"], 0)
                for token in ("fixture-key", "sensitive", "secret", "private body", "fixture query", "localhost"):
                    self.assertNotIn(token, json.dumps(report))
        self.assertEqual(len(sessions), 4)
        self.assertTrue(all(session.closed for session in sessions))

    async def test_missing_key_and_url_inputs_do_not_issue_requests(self) -> None:
        with patch("aiohttp.ClientSession._request", side_effect=AssertionError("unexpected network")):
            report = await probe("exa", [], _options())
            self.assertFalse(report["success"])
            self.assertEqual(report["requests"], [])
            with self.assertRaises(ValueError):
                await probe("exa", "test", _options(query="https://example.com"))
