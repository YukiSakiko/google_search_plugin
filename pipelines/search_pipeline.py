"""主搜索流程:engines → fetch → summarize。

搜索词由调用方(planner 经 web_search Tool 参数)直接给出,插件不再做
LLM 查询重写。工具调用结果由 host 的 maisaka.reasoning_engine 自动写入
``tool_records`` 表,插件本身不写库。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, NamedTuple
import logging
import sys

from ..core.cache import AsyncTTLCache
from ..core.urls import is_http_url
from .llm_runner import LLMCallError
from .prompts import build_summarize_prompt, format_results_for_prompt

if TYPE_CHECKING:
    from ..config import SearchBackendSection
    from ..search_engines.base import SearchResult
    from .content_fetcher import ContentFetcher
    from .engine_chain import EngineChain
    from .llm_runner import LLMRunner

logger = logging.getLogger(__name__)


class _Answer(NamedTuple):
    text: str
    cacheable: bool = True


def _source_link(index: int, result: SearchResult) -> str:
    title = " ".join(result.title.splitlines()).replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    return f"{index}. [{title}]({result.url})"


def _format_sources(results: list[SearchResult], max_total_chars: int, *, answer: str = "") -> str:
    """优先保留服务商答案，在剩余字数内追加完整来源。没有答案时仅列出可访问的来源。"""
    if max_total_chars > 0 and len(answer) > max_total_chars:
        return answer[: max_total_chars - 3] + "..." if max_total_chars > 3 else answer[:max_total_chars]
    heading = "\n\n【参考来源】：\n" if answer else "已找到相关结果，但总结服务暂时不可用，可手动查看：\n\n"
    remaining = max_total_chars - len(answer) - len(heading) if max_total_chars > 0 else None
    links: list[str] = []
    for row in results:
        if remaining is not None and len(row.title) + len(row.url) > remaining:
            continue
        if not is_http_url(row.url) or (not answer and not row.title):
            continue
        line = _source_link(len(links) + 1, row) if answer else f"- {row.title}: {row.url}"
        if remaining is not None:
            if len(line) > remaining:
                continue
            remaining -= len(line) + 1
        links.append(line)
        if answer and len(links) == 8:
            break
    if links:
        return answer + heading + "\n".join(links)
    if answer:
        return answer
    message = "搜索服务暂时不可用，请稍后再试。"
    return message[:max_total_chars] if max_total_chars > 0 else message


def _format_direct_results(
    results: list[SearchResult],
    max_content_length: int | None = None,
    max_total_chars: int = 24_000,
) -> str:
    """按排名优先保留完整条目。仅当首条本身超出总预算时才截短首条。"""
    sections: list[str] = []
    remaining = max_total_chars if max_total_chars > 0 else None
    for index, result in enumerate(results, start=1):
        header = _source_link(index, result)
        if result.published_at:
            header += f"\n发布时间：{result.published_at}"
        content = (result.content or result.abstract or result.snippet).strip()
        limit = max_content_length if max_content_length and max_content_length > 0 else len(content)
        truncated = len(content) > limit
        length = len(header) + (1 + min(len(content), limit) + 3 * truncated if content else 0)
        if remaining is not None:
            if length > remaining:
                if sections:
                    break
                if remaining <= len(header) + 4:
                    return "结果链接过长，无法在当前字数限制内展示。"[:remaining]
                limit = remaining - len(header) - 4
                truncated = True
            remaining -= length + 2
        if truncated:
            content = content[:limit] + "..."
        sections.append(f"{header}\n{content}" if content else header)
        if remaining is not None and remaining <= 0:
            break
    return "\n\n".join(sections)


class SearchPipeline:
    """主搜索流水线"""

    def __init__(
        self,
        *,
        backend_cfg: SearchBackendSection,
        engine_chain: EngineChain,
        content_fetcher: ContentFetcher,
        llm_runner: LLMRunner,
        resolve_bot_name: Callable[[], Awaitable[str]] | None = None,
    ) -> None:
        self._backend = backend_cfg
        self._engines = engine_chain
        self._fetcher = content_fetcher
        self._llm = llm_runner
        self._resolve_bot_name = resolve_bot_name
        self._cache = AsyncTTLCache[tuple[str, str, str | None], _Answer](
            maxsize=128, ttl=180, max_weight=4 * 1024 * 1024, weigh=lambda answer: sys.getsizeof(answer.text)
        )

    async def aclose(self) -> None:
        await self._cache.aclose()

    def clear_cache(self) -> None:
        self._cache.clear()

    async def run(
        self,
        question: str,
        *,
        bot_name: str = "",
        tavily_topic_override: str | None = None,
    ) -> str:
        """同一配置内合并重复请求。搜索词可能是大小写敏感的代码或网址。"""
        question = question.strip()
        if not question:
            return "请提供搜索关键词。"
        key = (question, bot_name, tavily_topic_override)
        answer = await self._cache.get_or_create(
            key,
            lambda: self._search(*key),
            cache_if=lambda value: value.cacheable and bool(value.text) and len(question) <= 4096,
        )
        return answer.text

    async def _search(self, question: str, bot_name: str, tavily_topic_override: str | None) -> _Answer:
        max_results = self._backend.max_results
        response = await self._engines.search_with_fallback(
            question,
            max_results,
            tavily_topic=tavily_topic_override,
        )
        results, last_engine = response
        if not results:
            return _Answer(f"关于「{question}」，我没有找到相关的网络信息。", cacheable=False)

        if response.delivery_mode == "direct":
            logger.info("%s 直接返回 API 搜索内容,跳过网页抓取与本地 LLM 总结", last_engine)
            # Keenable 和 Webz 按结果条数控制篇幅，不截断服务商返回的片段。
            limit = None if last_engine in {"keenable", "webz"} else self._backend.max_content_length
            return _Answer(_format_direct_results(results, limit, self._backend.max_total_direct_chars))

        direct = response.delivery_mode == "direct_answer" or (
            last_engine == "tavily" and self._backend.prefer_tavily_answer
        )
        if direct and response.inline_answer and response.inline_answer.strip():
            return _Answer(
                _format_sources(results, self._backend.max_total_direct_chars, answer=response.inline_answer.strip())
            )

        if last_engine != "tavily" and self._backend.fetch_content:
            # 只为前五个来源补正文，保留 You 已提供的 livecrawl 内容和原始排名。
            missing = [r for r in results[:5] if r.url and not r.content.strip()]
            if missing:
                await self._fetcher.fetch_batch(missing, last_success_engine=last_engine)

        if not bot_name and self._resolve_bot_name is not None:
            bot_name = await self._resolve_bot_name()
        formatted = format_results_for_prompt(results, max_content_length=self._backend.max_content_length)
        summarize_prompt = build_summarize_prompt(
            bot_name=bot_name,
            question=question,
            formatted_results=formatted,
        )
        logger.info("调用 LLM 对搜索结果进行总结")
        try:
            final_answer = await self._llm.generate(summarize_prompt)
        except LLMCallError:
            logger.warning("搜索结果总结失败，返回来源链接")
            final_answer = ""
        if final_answer and final_answer.strip():
            return _Answer(final_answer.strip())

        # 抓取的正文可能含个人信息，降级时只展示搜索引擎返回的来源。
        return _Answer(_format_sources(results, self._backend.max_total_direct_chars), cacheable=False)
