from __future__ import annotations

from datetime import datetime
from typing import Any

from ..core.urls import is_http_url
from .api_base import JsonApiEngine, as_rows, as_text
from .base import SearchResult, tidy_text
from .registry import EngineInput


def _tool_error(value: Any) -> bool:
    return isinstance(value, dict) and value.get("type") == "web_search_tool_result_error"


class DeepSeekEngine(JsonApiEngine):
    """DeepSeek 官方服务端联网搜索客户端。

    通过 DeepSeek 的 Anthropic 兼容接口 (/anthropic/v1/messages) 调用
    服务端的 web_search_20250305 检索工具，直接获取实时网页索引与生成的总结。
    """

    KEY_HEADER = "x-api-key"

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.base_url = self._resolve_endpoint_url(self.config.get("base_url") or "https://api.deepseek.com")
        self.model = self.config.get("model") or "deepseek-chat"
        self.max_tokens = int(self.config.get("max_tokens") or 2048)

    @staticmethod
    def _resolve_endpoint_url(base: str) -> str:
        """规范化 DeepSeek Anthropic 端点地址。"""
        url = str(base or "").strip().rstrip("/")
        if url.endswith("/messages"):
            return url
        if url.endswith("/anthropic/v1"):
            return f"{url}/messages"
        if url.endswith("/anthropic"):
            return f"{url}/v1/messages"
        return f"{url}/anthropic/v1/messages"

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = as_text(query)
        if not query:
            return []
        limit = self._limit(num_results)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": f"当前现实时间为：{now_str}。当搜索需要时效性时，请据此判断最新的信息。",
            "messages": [{"role": "user", "content": query}],
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        }
        data = await self._request_json(self.base_url, payload=payload, headers={"anthropic-version": "2023-06-01"})
        if not isinstance(data, dict):
            return []

        texts: list[str] = []
        results: list[SearchResult] = []
        seen: set[str] = set()
        for block in as_rows(data.get("content")):
            if not isinstance(block, dict):
                continue
            content = block.get("content")
            # 已取满来源后仍可能出现工具错误，不能把伴随的解释文字缓存成答案。
            if _tool_error(block) or (
                block.get("type") == "web_search_tool_result"
                and (_tool_error(content) or any(map(_tool_error, as_rows(content))))
            ):
                self._provider_failure("联网搜索工具执行失败")
                return []
            if block.get("type") == "text":
                text = as_text(block.get("text"))
                if text:
                    texts.append(text)
            elif block.get("type") == "web_search_tool_result":
                if not isinstance(content, list):
                    self._provider_failure("联网搜索工具未返回有效的结果列表")
                    return []
                for item in content:
                    if len(results) >= limit:
                        break
                    if not isinstance(item, dict):
                        continue
                    nested = item.get("web_search_result")
                    entry = nested if isinstance(nested, dict) else item
                    url = as_text(entry.get("url"))
                    title = tidy_text(entry.get("title"))
                    if not title or url in seen or not is_http_url(url):
                        continue
                    seen.add(url)
                    snippet = tidy_text(as_text(entry.get("snippet")) or as_text(entry.get("content")) or title)
                    results.append(SearchResult(title, url, snippet, abstract=snippet, rank=len(results)))

        answer = "\n".join(texts)
        if answer:
            results.insert(0, SearchResult("DeepSeek Summary", "", answer, abstract=answer, content=answer, rank=-1))
        return results
