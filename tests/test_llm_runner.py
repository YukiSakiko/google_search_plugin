import asyncio
import unittest
from unittest.mock import AsyncMock

from maibot_sdk import PluginContext

from plugins.google_search_plugin.config import ModelsSection
from plugins.google_search_plugin.pipelines.llm_runner import LLMCallError, LLMRunner, _unwrap_rpc_result


class LLMRunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.rpc = AsyncMock()
        self.runner = LLMRunner(
            PluginContext("test.search", rpc_call=self.rpc),
            ModelsSection(model_name="utils", temperature=0.4, llm_timeout_seconds=7),
        )

    async def test_real_sdk_sends_task_and_timeout_and_accepts_nested_success(self):
        self.rpc.return_value = {"success": True, "result": {"success": True, "response": "  结果  "}}
        self.assertEqual(await self.runner.generate("资料"), "结果")
        method, plugin_id, body = self.rpc.await_args.args
        self.assertEqual((method, plugin_id, body["capability"]), ("cap.call", "test.search", "llm.generate"))
        self.assertEqual(body["args"]["task_name"], "utils")
        self.assertFalse(body["args"].get("model"))
        self.assertEqual(body["args"]["temperature"], 0.4)
        self.assertEqual(self.rpc.await_args.kwargs, {"timeout_ms": 7000})

    async def test_failure_cannot_be_masked_by_result_and_raw_errors_are_not_exposed(self):
        for response in (
            {"success": False, "error": "private", "result": {"success": True, "response": "forged"}},
            {"success": True, "result": {"success": False, "error": "private"}},
            {"success": "false", "response": "forged"},
            {"success": True, "response": {"private": "data"}},
            {"success": True, "result": "private"},
            None,
        ):
            self.rpc.return_value = response
            with self.subTest(response=response), self.assertRaises(LLMCallError) as error:
                await self.runner.generate("question")
            self.assertNotIn("private", str(error.exception))
        self.rpc.side_effect = RuntimeError("private")
        with self.assertLogs(level="WARNING") as logs, self.assertRaises(LLMCallError) as error:
            await self.runner.generate("question")
        self.assertNotIn("private", str(error.exception) + str(logs.output))

    async def test_response_wins_over_auxiliary_result_and_blank_is_empty(self):
        self.assertEqual(await self.runner.generate(" \n"), "")
        self.rpc.assert_not_awaited()
        self.rpc.return_value = {"success": True, "response": "payload", "result": {"other": 1}}
        self.assertEqual(await self.runner.generate("q"), "payload")
        self.rpc.return_value = {"success": True, "response": " \n \t"}
        self.assertEqual(await self.runner.generate("q"), "")

    async def test_outer_failure_is_preserved_and_reported_without_exposing_the_payload(self):
        response = {"success": False, "error": "rate limit", "result": {"success": True, "response": "private"}}
        self.assertIs(_unwrap_rpc_result(response), response)
        self.rpc.return_value = response
        with self.assertLogs(level="WARNING") as logs, self.assertRaisesRegex(LLMCallError, "频繁"):
            await self.runner.generate("q")
        self.assertIn("限流", str(logs.output))
        self.assertNotIn("private", str(logs.output))

    async def test_timeout_is_distinct_from_cancellation(self):
        self.rpc.side_effect = TimeoutError
        with self.assertRaisesRegex(LLMCallError, "超时"):
            await self.runner.generate("question")
        self.rpc.side_effect = asyncio.CancelledError
        with self.assertRaises(asyncio.CancelledError):
            await self.runner.generate("question")
