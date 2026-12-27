from __future__ import annotations

from typing import Any

from ..core.urls import is_http_url
from .api_base import JsonApiEngine, as_rows, as_text
from .base import SearchResult, tidy_text
from .registry import EngineInput


class KeenableEngine(JsonApiEngine):
    """有配置时使用鉴权接口，只有从未配置密钥时才使用公共接口。"""

    ALLOW_ANONYMOUS = True
    # Keenable 的组织级限额不能靠切换密钥解决。
    SHARED_QUOTA_STATUSES = frozenset({402, 429})
    BASE_URL = "https://api.keenable.ai"
    SEARCH_ENDPOINT = "/v1/search"
    PUBLIC_ENDPOINT = "/v1/search/public"
    CLIENT_TITLE = "google_search_plugin"

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.published_after = as_text(self.config.get("published_after"))

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = as_text(query)
        if not query:
            return []
        limit = self._limit(num_results, 50)
        payload: dict[str, Any] = {"query": query, "max_results": limit}
        if self.published_after:
            payload["published_after"] = self.published_after
        endpoint = self.SEARCH_ENDPOINT if self.has_api_keys() else self.PUBLIC_ENDPOINT
        data = await self._request_json(
            self.BASE_URL + endpoint, payload=payload, headers={"X-Keenable-Title": self.CLIENT_TITLE}
        )
        if not isinstance(data, dict):
            return []
        results: list[SearchResult] = []
        seen: set[str] = set()
        for item in as_rows(data.get("results")):
            if not isinstance(item, dict):
                continue
            url = as_text(item.get("url"))
            if url in seen or not is_http_url(url):
                continue
            title = tidy_text(item.get("title")) or url
            snippet = as_text(item.get("snippet")) or as_text(item.get("description"))
            seen.add(url)
            results.append(SearchResult(title, url, snippet, abstract=snippet, rank=len(results)))
            if len(results) == limit:
                break
        return results
