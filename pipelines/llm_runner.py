"""用 MaiBot 的模型任务调用总结服务，兼容 Runner 转发的嵌套结果。"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from maibot_sdk import PluginContext

    from ..config import ModelsSection

logger = logging.getLogger(__name__)


class LLMCallError(RuntimeError):
    """总结调用失败。异常文本可能进入工具输出，只保留安全的错误概述。"""


def _response_text(result: object) -> str:
    for _ in range(4):
        if not isinstance(result, dict) or result.get("success") is not True:
            raise LLMCallError("总结服务调用失败")
        if "response" in result:
            text = result["response"]
            if text is None:
                return ""
            if not isinstance(text, str):
                raise LLMCallError("总结服务返回的内容格式无效")
            return text.strip()
        if "result" not in result:
            return ""
        result = result["result"]
    raise LLMCallError("总结服务返回的结果层级过多")


class LLMRunner:
    def __init__(self, ctx: PluginContext, model_config: ModelsSection) -> None:
        self._ctx = ctx
        self._config = model_config

    async def generate(self, prompt: str) -> str:
        if not prompt or prompt.isspace():
            return ""

        timeout = self._config.llm_timeout_seconds
        task = self._config.model_name
        logger.debug("调用总结任务 %s，提示长度 %d，超时 %ds", task, len(prompt), timeout)
        try:
            # RPC 负责实际截止时间，外层给跨进程结果留少量传递时间。
            async with asyncio.timeout(timeout + 5):
                result = await self._ctx.llm.generate(
                    prompt=prompt,
                    task_name=task,
                    temperature=self._config.temperature,
                    timeout_ms=timeout * 1000,
                )
        except TimeoutError:
            raise LLMCallError(f"总结服务调用超时 ({timeout}s)") from None
        except Exception as exc:
            logger.warning("总结任务 %s 调用异常 (%s)", task, type(exc).__name__)
            raise LLMCallError("总结服务暂时不可用") from None
        return _response_text(result)
