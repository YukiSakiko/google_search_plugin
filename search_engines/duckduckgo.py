"""通过 DDGS 进行网页和图片搜索，在插件线程池内隔离同步调用。"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..core.urls import is_http_url
from ..core.workers import run_worker
from .base import BaseSearchEngine, SearchResult, tidy_text

logger = logging.getLogger(__name__)


def _ddgs_search(query: str, *, proxy: str | None, timeout: float, images: bool, params: dict[str, Any]) -> list:
    # DDGS 本身和它的后端都可能在第一次搜索时才导入。未安装时只跳过该引擎。
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    try:
        with DDGS(proxy=proxy, timeout=timeout) as ddgs:
            return (ddgs.images if images else ddgs.text)(query, **params)
    except DDGSException as exc:
        if "No results found" in str(exc):
            return []
        raise OSError("DDGS 搜索失败") from None


class DuckDuckGoEngine(BaseSearchEngine):
    async def _search(self, query: str, limit: int, *, images: bool) -> list[dict]:
        if not query.strip():
            return []
        timeout = self.TIMEOUT if self.TIMEOUT > 0 else 10
        params = {
            "max_results": limit,
            "region": self.config.get("region", "wt-wt"),
            "safesearch": self.config.get("safesearch", "moderate"),
        }
        if not images:
            params["backend"] = self.config.get("backend", "auto")
        if self.config.get("timelimit") not in (None, "", "none"):
            params["timelimit"] = self.config["timelimit"]
        try:
            async with asyncio.timeout(timeout):
                rows = await run_worker(
                    _ddgs_search,
                    query.strip(),
                    proxy=self.proxy or None,
                    timeout=timeout,
                    images=images,
                    params=params,
                    workers=self.config.get("_workers"),
                )
        except ImportError:
            logger.warning("DDGS 或其依赖未安装，跳过 DuckDuckGo")
            return []
        except (OSError, ValueError) as exc:
            if self.config.get("_raise_api_errors"):
                raise
            logger.warning("DDGS 请求失败，异常类型 %s", type(exc).__name__)
            return []
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        limit = num_results if num_results > 0 else self.max_results
        results = []
        seen = set()
        for row in await self._search(query, limit, images=False):
            url = row.get("href")
            if not is_http_url(url) or url in seen:
                continue
            seen.add(url)
            snippet = tidy_text(row.get("body"))
            results.append(SearchResult(tidy_text(row.get("title")) or url, url, snippet, snippet, len(results)))
            if len(results) >= limit:
                break
        return results

    async def search_images(self, query: str, num_results: int) -> list[dict[str, str]]:
        limit = num_results if num_results > 0 else self.max_results
        results = []
        seen = set()
        for row in await self._search(query, limit, images=True):
            image = row.get("image")
            if not is_http_url(image) or image in seen:
                continue
            seen.add(image)
            thumbnail = row.get("thumbnail")
            results.append(
                {
                    "image": image,
                    "title": tidy_text(row.get("title")) or query,
                    "thumbnail": thumbnail if is_http_url(thumbnail) else image,
                }
            )
            if len(results) >= limit:
                break
        return results
