"""有界的单页与批量正文抓取。所有普通页面和图片来源都使用公网下载策略。"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING
import asyncio
import hashlib
import logging
import random
import sys

from ..core.cache import AsyncTTLCache
from ..core.html import extract_article
from ..core.urls import is_http_url
from ..core.workers import WorkerPool, run_worker
from .public_fetch import HTML_TYPES, MAX_HTML_BYTES, PublicFetchPool, fetch_public_resource, is_public_destination
from .zhihu_extractor import _parse_zhihu_target

if TYPE_CHECKING:
    from ..config import EnginesSection, SearchBackendSection
    from ..search_engines.base import SearchResult
    from ..search_engines.you import YouContentsClient
    from .zhihu_extractor import ZhihuExtractor

logger = logging.getLogger(__name__)
_SOFT_TIMEOUT = 3.5
_MAX_PAGES = 5
_MIN_PAGES = 2
_ENOUGH_PAGES = 4


class ContentFetcher:
    _extract_page = staticmethod(extract_article)

    def __init__(
        self,
        *,
        backend_cfg: SearchBackendSection,
        engines_cfg: EnginesSection,
        you_contents: YouContentsClient | None = None,
        you_contents_factory: Callable[[], YouContentsClient | None] | None = None,
        zhihu_extractor: ZhihuExtractor,
        workers: WorkerPool | None = None,
        fetch_pool: PublicFetchPool | None = None,
    ) -> None:
        self._backend = backend_cfg
        self._engines = engines_cfg
        self._you_contents = you_contents
        self._you_contents_factory = you_contents_factory
        self._zhihu = zhihu_extractor
        self._workers = workers
        self._fetch_pool = fetch_pool
        self._max_length = backend_cfg.max_content_length or 50_000
        self._cache = AsyncTTLCache[tuple[str, bytes], str | None](
            maxsize=256, ttl=600, max_inflight=6, max_weight=2 * 1024 * 1024, weigh=sys.getsizeof
        )

    async def aclose(self) -> None:
        await self._cache.aclose()
        await self._zhihu.aclose()

    async def fetch_single(self, session: object = None, url: str | None = None) -> str | None:
        """兼容旧调用 fetch_single(session, url)，不继承外部会话的 Cookie 或认证设置。"""
        if url is None and isinstance(session, str):
            url = session
        if not url or not is_http_url(url):
            return None
        return await self._fetch(url, authenticated=self._zhihu.can_handle(url))

    async def fetch_public_excerpt(self, url: str) -> str | None:
        """反搜来源既不携带知乎 Cookie，也不读取已认证页面的缓存。"""
        if not is_http_url(url):
            return None
        return await self._fetch(url, authenticated=False)

    async def _fetch(self, url: str, *, authenticated: bool) -> str | None:
        try:
            async with asyncio.timeout(self._backend.content_timeout):
                if authenticated and (target := _parse_zhihu_target(url)):
                    key = target.kind, hashlib.sha256((target.answer_id or target.entity_id).encode("ascii")).digest()
                    try:
                        text = await self._cache.get_or_create(key, lambda: self._zhihu.fetch(url))
                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                        logger.warning("知乎专用抓取失败，异常类型 %s", type(exc).__name__)
                    else:
                        if text:
                            return text
                # 先释放专用抓取的在途名额，再从无凭证会话读取，不能嵌套占满六个名额。
                key = "public", hashlib.sha256(url.partition("#")[0].encode()).digest()
                return await self._cache.get_or_create(key, lambda: self._read_public(url))
        except (OSError, ValueError) as exc:
            logger.info("网页抓取失败，异常类型 %s", type(exc).__name__)
            return None

    async def _read_public(self, url: str) -> str | None:
        agents = self._backend.user_agents
        response = await fetch_public_resource(
            url,
            proxy=self._backend.proxy or None,
            timeout=self._backend.content_timeout,
            max_bytes=MAX_HTML_BYTES,
            allowed_types=HTML_TYPES,
            pool=self._fetch_pool,
            **({"user_agent": random.choice(agents)} if agents else {}),
        )
        return await run_worker(
            self._extract_page,
            response.body,
            response.charset,
            url,
            self._max_length,
            response.content_type,
            workers=self._workers,
        )

    async def _fetch_you(self, urls: list[str], engine: str) -> dict[str, str]:
        if not self._engines.you_contents_enabled or not (
            self._engines.you_contents_force or engine in {"you", "you_news"}
        ):
            return {}
        try:
            client = self._you_contents
            if client is None and self._you_contents_factory is not None:
                client = self._you_contents_factory()
            if client is None or not client.has_api_keys():
                return {}
            async with asyncio.timeout(self._backend.content_timeout / 2):
                allowed = await asyncio.gather(*(is_public_destination(url) for url in urls))
                public = [url for url, ok in zip(urls, allowed, strict=True) if ok]
                if not public:
                    return {}
                contents = await client.fetch_contents(public)
                return {
                    url: text[: self._max_length]
                    for url in public
                    if isinstance(text := contents.get(url), str) and text.strip()
                }
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            logger.info("You 正文服务暂不可用，异常类型 %s", type(exc).__name__)
            return {}

    async def fetch_batch(self, results: list[SearchResult], *, last_success_engine: str) -> list[SearchResult]:
        """保留原排名和内联正文。补齐四篇立即返回，有两篇时最多等待 3.5 秒。"""
        existing = {row.url: row.content for row in results if row.content.strip()}
        missing: dict[str, None] = {}
        for row in results:
            if row.content.strip():
                continue
            if row.url in existing:
                row.content = existing[row.url]
            elif len(missing) < _MAX_PAGES and is_http_url(row.url):
                missing[row.url] = None
        urls = list(missing)
        if not urls:
            return results
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + self._backend.content_timeout
        contents = await self._fetch_you(urls, last_success_engine)
        jobs = {}
        if len(contents) < _ENOUGH_PAGES:
            jobs = {asyncio.create_task(self.fetch_single(url)): url for url in urls if url not in contents}
        pending = set(jobs)
        try:
            while pending and len(contents) < _ENOUGH_PAGES:
                cutoff = min(deadline, started + _SOFT_TIMEOUT) if len(contents) >= _MIN_PAGES else deadline
                done, pending = await asyncio.wait(
                    pending, timeout=max(0, cutoff - loop.time()), return_when=asyncio.FIRST_COMPLETED
                )
                if not done:
                    break
                for task in done:
                    try:
                        content = task.result()
                    except (OSError, RuntimeError, ValueError) as exc:
                        logger.warning("单页抓取失败，异常类型 %s", type(exc).__name__)
                        continue
                    if content:
                        contents[jobs[task]] = content
        finally:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        for row in results:
            if not row.content.strip() and row.url in contents:
                row.content = contents[row.url]
        return results
