from __future__ import annotations

from ..core.urls import is_http_url
from .api_base import JsonApiEngine, as_rows, as_text
from .base import SearchResult, tidy_text
from .registry import EngineInput


class TavilyEngine(JsonApiEngine):
    """Tavily 搜索结果和服务端回答一同交给本地总结。"""

    BASE_URL = "https://api.tavily.com"
    SEARCH_ENDPOINT = "/search"
    KEY_HEADER = None

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.search_depth = self.config.get("search_depth", "basic")
        self.include_raw_content = self.config.get("include_raw_content", False)
        self.include_answer = self.config.get("include_answer", True)
        self.topic = as_text(self.config.get("topic"))
        self.turbo = self.config.get("turbo", False)

    async def search(self, query: str, num_results: int, *, topic: str | None = None) -> list[SearchResult]:
        query = as_text(query)
        if not query:
            return []
        limit = self._limit(num_results)
        payload = {
            "query": query,
            "search_depth": self.search_depth,
            "max_results": limit,
            "include_answer": self.include_answer,
            "include_raw_content": self.include_raw_content,
            "turbo": self.turbo,
        }
        topic = self.topic if topic is None else as_text(topic)
        if topic:
            payload["topic"] = topic
        data = await self._request_json(self.BASE_URL + self.SEARCH_ENDPOINT, payload=payload)
        if not isinstance(data, dict):
            return []
        results: list[SearchResult] = []
        for item in as_rows(data.get("results")):
            if not isinstance(item, dict):
                continue
            url = as_text(item.get("url"))
            title = tidy_text(item.get("title"))
            if not title or not is_http_url(url):
                continue
            excerpt = as_text(item.get("content")) or as_text(item.get("snippet"))
            content = as_text(item.get("raw_content")) or excerpt
            snippet = tidy_text((excerpt or content)[:500])
            results.append(SearchResult(title, url, snippet, abstract=snippet, content=content, rank=len(results)))
            if len(results) == limit:
                break

        answer = as_text(data.get("answer"))
        if results and answer:
            results.insert(0, SearchResult("Tavily Summary", "", answer, abstract=answer, content=answer, rank=-1))
        return results
