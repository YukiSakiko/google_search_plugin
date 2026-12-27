"""单页访问与总结。"""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from ..core.cache import AsyncTTLCache
from ..core.urls import is_http_url as is_url
from .llm_runner import LLMCallError
from .prompts import build_url_summarize_prompt

if TYPE_CHECKING:
    from .content_fetcher import ContentFetcher
    from .llm_runner import LLMRunner

logger = logging.getLogger(__name__)
__all__ = ["UrlPipeline", "is_url"]


class UrlPipeline:
    def __init__(
        self,
        *,
        content_fetcher: ContentFetcher,
        llm_runner: LLMRunner,
        resolve_bot_name: Callable[[], Awaitable[str]] | None = None,
        max_content_length: int = 0,
    ) -> None:
        self._fetcher = content_fetcher
        self._llm = llm_runner
        self._resolve_bot_name = resolve_bot_name
        self._max_content_length = max_content_length
        self._cache = AsyncTTLCache[tuple[bytes, str], str](
            maxsize=256, ttl=600, max_weight=2 * 1024 * 1024, weigh=sys.getsizeof
        )

    def clear_cache(self) -> None:
        self._cache.clear()

    async def aclose(self) -> None:
        await self._cache.aclose()

    async def run(self, url: str, *, bot_name: str = "") -> str:
        """只缓存成功的总结。避免把带签名的长 URL 长期保存在缓存键中。"""
        if not is_url(url):
            return ""
        key = hashlib.sha256(url.partition("#")[0].encode()).digest(), bot_name
        try:
            return await self._cache.get_or_create(key, lambda: self._summarize(url, bot_name))
        except LLMCallError:
            logger.warning("网页总结暂不可用")
            return "已抓取该网页，但总结服务暂时不可用，请稍后再试。"

    async def _summarize(self, url: str, bot_name: str) -> str:
        content = await self._fetcher.fetch_single(url)
        if not content:
            return ""
        if not bot_name and self._resolve_bot_name is not None:
            bot_name = await self._resolve_bot_name()
        # 查询串可能含一次性签名，模型只需正文与来源路径。
        source = url.partition("?")[0].partition("#")[0]
        prompt = build_url_summarize_prompt(
            bot_name=bot_name, url=source, content=content, max_content_length=self._max_content_length
        )
        answer = await self._llm.generate(prompt)
        if not answer or not answer.strip():
            raise LLMCallError("网页总结为空")
        return answer.strip()
