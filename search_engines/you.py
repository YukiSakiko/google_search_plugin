"""You 搜索、新闻、图片和正文 API。"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import chain
from typing import Any
import asyncio

from ..core.http import session_scope
from ..core.urls import is_http_url
from .api_base import JsonApiEngine, as_rows, as_text
from .base import SearchResult, image_candidate_limit, tidy_text
from .registry import EngineInput


def _first_snippet(value: Any) -> str:
    if isinstance(value, list):
        return next((text for item in value if (text := as_text(item))), "")
    return as_text(value)


def _pick_contents(value: Any, preferred: str = "markdown") -> str:
    if not isinstance(value, dict):
        return ""
    fallback = "html" if preferred == "markdown" else "markdown"
    return as_text(value.get(preferred)) or as_text(value.get(fallback))


def _parse_results(items: Iterable[Any], limit: int) -> list[SearchResult]:
    results: list[SearchResult] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = as_text(item.get("url"))
        title = tidy_text(item.get("title"))
        if not title or url in seen or not is_http_url(url):
            continue
        seen.add(url)
        snippet = tidy_text(_first_snippet(item.get("snippets")) or item.get("description"))
        results.append(
            SearchResult(
                title,
                url,
                snippet,
                abstract=snippet,
                content=_pick_contents(item.get("contents")),
                rank=len(results),
            )
        )
        if len(results) == limit:
            break
    return results


class YouSearchEngine(JsonApiEngine):
    BASE_URL = "https://ydc-index.io"
    SEARCH_ENDPOINT = "/v1/search"

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = as_text(query)
        if not query:
            return []
        limit = self._limit(num_results)
        params: dict[str, Any] = {"query": query, "count": limit}
        offset = self.config.get("offset")
        if type(offset) is int:
            params["offset"] = min(max(offset, 0), 9)
        for name in ("freshness", "country", "language", "safesearch", "livecrawl", "livecrawl_formats"):
            if value := as_text(self.config.get(name)):
                params[name] = value
        data = await self._request_json(self.BASE_URL + self.SEARCH_ENDPOINT, params=params)
        groups = data.get("results") if isinstance(data, dict) else None
        if not isinstance(groups, dict):
            return []
        return _parse_results(chain(as_rows(groups.get("web")), as_rows(groups.get("news"))), limit)


class YouLiveNewsEngine(JsonApiEngine):
    BASE_URL = "https://api.ydc-index.io"
    NEWS_ENDPOINT = "/livenews"

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = as_text(query)
        if not query:
            return []
        limit = self._limit(num_results)
        data = await self._request_json(self.BASE_URL + self.NEWS_ENDPOINT, params={"q": query, "count": limit})
        news = data.get("news") if isinstance(data, dict) else None
        return _parse_results(as_rows(news.get("results")), limit) if isinstance(news, dict) else []


class YouContentsClient(JsonApiEngine):
    MAX_URLS_PER_REQUEST = 10
    BASE_URL = "https://ydc-index.io"
    CONTENTS_ENDPOINT = "/v1/contents"

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.format = "html" if self.config.get("format") == "html" else "markdown"
        self._slots = asyncio.Semaphore(3)

    async def fetch_contents(self, urls: list[str]) -> dict[str, str]:
        if not urls or not self._available_keys():
            return {}
        candidates = dict.fromkeys(url for url in urls if isinstance(url, str))
        unique = [url for url in candidates if is_http_url(url)]
        if not unique:
            return {}
        output: dict[str, str] = {}
        size = self.MAX_URLS_PER_REQUEST
        starts = iter(range(0, len(unique), size))

        async def consume_batches() -> None:
            for start in starts:
                batch = unique[start : start + size]
                async with self._slots:
                    data = await self._request_json(
                        self.BASE_URL + self.CONTENTS_ENDPOINT,
                        payload={"urls": batch, "format": self.format},
                        batch_session=session,
                    )
                remaining = set(batch)
                for item in as_rows(data):
                    if not isinstance(item, dict):
                        continue
                    url = as_text(item.get("url"))
                    if url in remaining and (content := _pick_contents(item, self.format)):
                        output[url] = content
                        remaining.remove(url)
                        if not remaining:
                            break

        # 每轮最多三个工作协程，共用一次会话和整个批次的截止时间。超时仍保留已完成的网页。
        try:
            async with (
                asyncio.timeout(self.TIMEOUT),
                session_scope(self.config.get("_transport")) as session,
                asyncio.TaskGroup() as tasks,
            ):
                for _ in range(min(3, (len(unique) + size - 1) // size)):
                    tasks.create_task(consume_batches())
        except TimeoutError:
            self._logger.warning("You Contents 抓取超时，已完成 %d 个网页", len(output))
        return {url: output[url] for url in unique if url in output}


class YouImagesEngine(JsonApiEngine):
    BASE_URL = "https://image-search.ydc-index.io"
    IMAGES_ENDPOINT = "/images"

    async def search_images(self, query: str, num_results: int) -> list[dict[str, str]]:
        query = as_text(query)
        if not query:
            return []
        limit = image_candidate_limit(self.max_results, num_results)
        data = await self._request_json(self.BASE_URL + self.IMAGES_ENDPOINT, params={"q": query})
        images = data.get("images") if isinstance(data, dict) else None
        if not isinstance(images, dict):
            return []
        results: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in as_rows(images.get("results")):
            if not isinstance(item, dict):
                continue
            image_url = as_text(item.get("image_url"))
            if image_url in seen or not is_http_url(image_url):
                continue
            seen.add(image_url)
            title = as_text(item.get("title")) or query
            page_url = as_text(item.get("page_url"))
            if is_http_url(page_url):
                title = f"{title} ({page_url})"
            results.append({"image": image_url, "title": title, "thumbnail": image_url})
            if len(results) == limit:
                break
        return results
