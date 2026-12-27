"""用 MaiBot 的模型任务调用总结服务，兼容 Runner 转发的嵌套结果。"""

from __future__ import annotations

from typing import TYPE_CHECKING
import asyncio
import logging

if TYPE_CHECKING:
    from maibot_sdk import PluginContext

    from ..config import ModelsSection

logger = logging.getLogger(__name__)


class LLMCallError(RuntimeError):
    """总结调用失败。异常文本可能进入工具输出，只保留安全的错误概述。"""


def _unwrap_rpc_result(result: object) -> object:
    """只展开成功的转发层。失败原文保留在 RPC 边界，不写进日志或聊天。"""
    for _ in range(4):
        if (
            not isinstance(result, dict)
            or result.get("success") is not True
            or "response" in result
            or not isinstance(result.get("result"), dict)
        ):
            return result
        result = result["result"]
    raise LLMCallError("总结服务返回的结果层级过多")


def _response_text(result: object) -> str:
    payload = _unwrap_rpc_result(result)
    if not isinstance(payload, dict) or payload.get("success") is not True:
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, str) and error.strip().lower() in {"rate limit", "rate_limit", "too many requests", "429"}:
            logger.warning("总结服务触发限流")
            raise LLMCallError("总结服务请求过于频繁")
        raise LLMCallError("总结服务调用失败")
    if "response" not in payload and "result" in payload:
        raise LLMCallError("总结服务返回的内容格式无效")
    text = payload.get("response")
    if text is None:
        return ""
    if not isinstance(text, str):
        raise LLMCallError("总结服务返回的内容格式无效")
    return text.strip()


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
        deadline = asyncio.timeout(timeout + 5)
        try:
            # RPC 负责实际截止时间，外层给跨进程结果留少量传递时间。
            async with deadline:
                result = await self._ctx.llm.generate(
                    prompt=prompt,
                    task_name=task,
                    temperature=self._config.temperature,
                    timeout_ms=timeout * 1000,
                )
        except TimeoutError:
            source = "外层等待" if deadline.expired() else "宿主 RPC"
            seconds = timeout + 5 if deadline.expired() else timeout
            logger.warning("总结任务 %s 的%s超时 (%ds)", task, source, seconds)
            raise LLMCallError(f"总结服务调用超时 ({seconds}s)") from None
        except Exception as exc:  # noqa: BLE001 - 宿主可转发不同模型客户端的异常，只记录类型。
            logger.warning("总结任务 %s 调用异常 (%s)", task, type(exc).__name__)
            raise LLMCallError("总结服务暂时不可用") from None
        return _response_text(result)
