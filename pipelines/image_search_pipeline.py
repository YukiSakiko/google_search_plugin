"""按序查找图片，短期复用候选链接，成功返回后再记入去重历史。"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal
from weakref import WeakValueDictionary

from ..core.cache import AsyncTTLCache
from ..core.image_media import encode_image
from ..core.urls import is_http_url
from ..core.workers import run_worker
from ..search_engines.base import IMAGE_CANDIDATE_BATCH_SIZE, image_candidate_limit
from .engine_chain import EngineChain
from .public_fetch import MAX_IMAGE_BYTES, fetch_public_resource

if TYPE_CHECKING:
    from ..config import EnginesSection, SearchBackendSection
    from ..core.http import HttpTransport
    from ..core.workers import WorkerPool
    from .public_fetch import PublicFetchPool

logger = logging.getLogger(__name__)
ImageSearchStatus = Literal["ok", "no_results", "no_unique", "all_failed"]
ImageResult = tuple[ImageSearchStatus, str | None, str | None, str]
_IMAGE_ENGINES = ("you_images", "bing", "sogou", "duckduckgo")
_REPEAT_WINDOW = 30 * 60
_SEARCH_BUDGET = 28


class ImageSearchPipeline:
    def __init__(
        self,
        *,
        engines_cfg: EnginesSection,
        backend_cfg: SearchBackendSection,
        engine_chain: EngineChain | None = None,
        transport: HttpTransport | None = None,
        fetch_pool: PublicFetchPool | None = None,
        workers: WorkerPool | None = None,
    ) -> None:
        self._chain = engine_chain or EngineChain(engines_cfg, backend_cfg, transport=transport, workers=workers)
        self._backend = backend_cfg
        self._fetch_pool = fetch_pool
        self._workers = workers
        self._order = tuple(name for name in _IMAGE_ENGINES if getattr(engines_cfg, f"{name}_enabled"))
        self._candidates = AsyncTTLCache[tuple[str, str], tuple[str, ...]](
            maxsize=128, ttl=600, max_inflight=8, max_weight=1_000_000, weigh=lambda urls: sum(map(len, urls))
        )
        self._image_history = AsyncTTLCache[str, deque[tuple[str, float]]](maxsize=200, ttl=_REPEAT_WINDOW)
        self._history_size = min(max(30, backend_cfg.max_results * 3), 150)
        self._query_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._downloads = asyncio.Semaphore(4)
        self._decodes = asyncio.Semaphore(2)
        self._last_engine = ContextVar[str | None]("image_search_engine", default=None)
        self._closed = False

    @property
    def last_engine(self) -> str | None:
        return self._last_engine.get()

    async def find_unique_image_b64(self, query: str) -> tuple[ImageSearchStatus, str | None, str | None]:
        status, b64, url, _ = await self.find_unique_image_media(query)
        return status, b64, url

    async def find_unique_image_media(self, query: str) -> ImageResult:
        self._last_engine.set(None)
        query = query.strip()
        if not query:
            return "no_results", None, None, ""
        if len(query) > 256:
            raise ValueError("图片搜索关键词不能超过 256 个字符")
        try:
            async with asyncio.timeout(_SEARCH_BUDGET):
                return await self._find(query)
        except TimeoutError:
            return "all_failed", None, None, ""

    async def _find(self, query: str) -> ImageResult:
        had_results = tried_download = False
        attempted: set[str] = set()
        for name in self._order:
            if self._closed:
                break
            key = (name, query)
            urls = await self._candidates.get_or_create(key, lambda name=name: self._load_candidates(name, query))
            if not urls:
                continue
            had_results = True
            # 同一查询可合并服务端请求，但选图与确认发送要串行，避免并发返回同一张图。
            async with self._query_locks.setdefault(query, asyncio.Lock()):
                history = self._image_history.get(query)
                now = time.monotonic()
                while history and now - history[0][1] >= _REPEAT_WINDOW:
                    history.popleft()
                recent = {url for url, _ in history or ()}
                candidates = [url for url in urls if url not in recent and url not in attempted]
                if not candidates:
                    continue
                random.shuffle(candidates)
                tried_download = True
                selected = candidates[:IMAGE_CANDIDATE_BATCH_SIZE]
                attempted.update(selected)
                result = await self._race(selected)
                if result is None:
                    self._candidates.pop(key)
                    continue
                b64, url, mime = result
                if history is None:
                    history = deque(maxlen=self._history_size)
                history.append((url, time.monotonic()))
                self._image_history.put(query, history)
                self._last_engine.set(name)
                return "ok", b64, url, mime
        if tried_download:
            return "all_failed", None, None, ""
        return ("no_unique" if had_results else "no_results"), None, None, ""

    async def _load_candidates(self, name: str, query: str) -> tuple[str, ...]:
        limit = image_candidate_limit(self._backend.max_results)
        try:
            engine = self._chain.get_engine(name)
            if name == "you_images" and not engine.has_api_keys():
                return ()
            async with asyncio.timeout(min(8, self._backend.timeout)):
                rows = await engine.search_images(query, limit)
        except Exception as exc:  # noqa: BLE001 - 隔离第三方引擎故障，异常可能含代理凭据。
            logger.warning("%s 图片搜索失败：%s", name, type(exc).__name__)
            return ()
        urls: dict[str, None] = {}
        for row in rows or ():
            url = row.get("image") if isinstance(row, dict) else None
            if isinstance(url, str) and len(url) <= 4096 and is_http_url(url):
                urls[url] = None
                if len(urls) >= limit:
                    break
        return tuple(urls)

    async def _download(self, url: str) -> tuple[str, str, str] | None:
        try:
            async with self._downloads:
                response = await fetch_public_resource(
                    url, proxy=self._backend.proxy, timeout=min(self._backend.content_timeout, 5),
                    max_bytes=MAX_IMAGE_BYTES, image_only=True, pool=self._fetch_pool,
                )
                async with self._decodes:
                    encoded, mime = await run_worker(encode_image, response.body, workers=self._workers)
                return encoded, url, mime
        except (OSError, ValueError) as exc:
            logger.debug("跳过不可用的候选图片：%s", type(exc).__name__)
            return None

    async def _race(self, candidates: list[str]) -> tuple[str, str, str] | None:
        remaining = deque(candidates)
        active: set[asyncio.Task[tuple[str, str, str] | None]] = set()
        limit = 3
        try:
            async with asyncio.timeout(12):
                while active or remaining:
                    while remaining and len(active) < limit:
                        active.add(asyncio.create_task(self._download(remaining.popleft())))
                    done, _ = await asyncio.wait(
                        active,
                        timeout=0.5 if remaining and limit == 3 else None,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        # 三条链接同时卡住时，额外试一张；仍受插件级四路下载上限约束。
                        limit = 4
                    for task in done:
                        active.remove(task)
                        if result := task.result():
                            return result
        except TimeoutError:
            return None
        finally:
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
        return None

    async def aclose(self) -> None:
        self._closed = True
        await self._candidates.aclose()
        await self._image_history.aclose()
