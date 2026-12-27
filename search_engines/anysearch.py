from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..core.urls import is_http_url
from .api_base import JsonApiEngine, as_rows, as_text
from .base import SearchResult, tidy_text
from .registry import EngineInput


def _json_params(value: Any) -> Any:
    """请求体只在引擎构造时从只读配置转换一次。"""
    if isinstance(value, Mapping):
        return {key: _json_params(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(map(_json_params, value))
    return value


class AnySearchEngine(JsonApiEngine):
    """Search AnySearch's unified API without local crawling or synthesis."""

    ALLOW_ANONYMOUS = True
    KEY_HEADER = "Authorization"
    KEY_PREFIX = "Bearer "
    BASE_URL = "https://api.anysearch.com"
    SEARCH_ENDPOINT = "/v1/search"

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.tag = str(self.config.get("tag") or "").strip()
        self.zone = str(self.config.get("zone") or "").strip()
        self.language = str(self.config.get("language") or "").strip()
        params = self.config.get("params")
        if params is None:
            self.params = {}
        elif isinstance(params, Mapping):
            self.params = _json_params(params)
        else:
            raise ValueError("AnySearch params must be a JSON object.")
        self.format = self.config.get("format") or "json"
        if self.zone == "auto":
            self.zone = ""
        if self.zone not in ("", "cn", "intl"):
            raise ValueError("AnySearch zone must be empty, cn, or intl.")
        if self.format not in ("json", "markdown"):
            raise ValueError("AnySearch format must be json or markdown.")

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = as_text(query)
        if not query:
            return []
        limit = self._limit(num_results, 10)
        payload = {"query": query, "max_results": limit, "format": self.format}
        for field in ("tag", "zone", "language", "params"):
            value = getattr(self, field)
            if value:
                payload[field] = value
        data = await self._request_json(self.BASE_URL + self.SEARCH_ENDPOINT, payload=payload)
        if not isinstance(data, dict):
            return []
        code = data.get("code")
        if type(code) is not int or code != 0:
            self._provider_failure("返回了无效的业务状态码")
            return []
        data = data.get("data")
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
            snippet = as_text(item.get("snippet"))
            content = as_text(item.get("content")) or snippet
            preview = tidy_text((snippet or content)[:500])
            seen.add(url)
            results.append(SearchResult(title, url, preview, abstract=preview, content=content, rank=len(results)))
            if len(results) == limit:
                break
        return results
