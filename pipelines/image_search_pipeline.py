"""按序查找图片，短期复用候选链接，成功返回后再记入去重历史。"""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple
from weakref import WeakValueDictionary
import asyncio
import logging
import random
import time

from ..core.cache import AsyncTTLCache
from ..core.image_media import encode_image
from ..core.urls import is_http_url
from ..core.workers import run_worker
from ..search_engines.base import IMAGE_CANDIDATE_BATCH_SIZE, image_candidate_limit
from ..search_engines.registry import ENGINE_SPECS
from .engine_chain import EngineChain
from .public_fetch import MAX_IMAGE_BYTES, fetch_public_resource

if TYPE_CHECKING:
    from ..config import EnginesSection, SearchBackendSection
    from ..core.http import HttpTransport
    from ..core.workers import WorkerPool
    from ..search_engines.protocols import ImageSearchEngine
    from .public_fetch import PublicFetchPool

logger = logging.getLogger(__name__)
ImageSearchStatus = Literal["ok", "no_results", "no_unique", "all_failed"]
ImageResult = tuple[ImageSearchStatus, str | None, str | None, str]
_IMAGE_ENGINES = ("you_images", "bing", "sogou", "duckduckgo")
_REPEAT_WINDOW = 30 * 60
_SEARCH_BUDGET = 28
_DOWNLOAD_BUDGET = 12
_HEDGE_DELAY = 2.0
_STALL_DELAY = 0.35
_REPLACEMENT_DELAY = 1.5


class ImageSearchOutcome(NamedTuple):
    status: ImageSearchStatus
    b64: str | None = None
    url: str | None = None
    mime_type: str = ""
    engine: str | None = None


@dataclass
class _Reservations:
    urls: set[str] = field(default_factory=set)
    released: asyncio.Event = field(default_factory=asyncio.Event)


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
        self._inflight_urls: WeakValueDictionary[str, _Reservations] = WeakValueDictionary()
        self._downloads = asyncio.Semaphore(4)
        self._decodes = asyncio.Semaphore(2)
        self._closed = False

    async def find_unique_image_media(self, query: str) -> ImageResult:
        result = await self.find_unique_image(query)
        return result.status, result.b64, result.url, result.mime_type

    async def find_unique_image(self, query: str) -> ImageSearchOutcome:
        query = query.strip()
        if not query:
            return ImageSearchOutcome("no_results")
        if len(query) > 256:
            raise ValueError("图片搜索关键词不能超过 256 个字符")
        try:
            async with asyncio.timeout(_SEARCH_BUDGET):
                return await self._find(query)
        except TimeoutError:
            return ImageSearchOutcome("all_failed")

    async def _candidate_sets(self, query: str) -> AsyncIterator[tuple[str, tuple[str, ...], int]]:
        async def candidates(name: str) -> tuple[str, ...]:
            return await self._candidates.get_or_create((name, query), lambda: self._load_candidates(name, query))

        order = self._order
        index = 0
        while index < len(order) and not self._closed:
            primary = order[index]
            index += 1
            if not (
                self._backend.parallel_fallback and index < len(order)
                and ENGINE_SPECS[primary].allow_parallel and ENGINE_SPECS[order[index]].allow_parallel
            ):
                yield primary, await candidates(primary), len(order) - index
                continue

            first = asyncio.create_task(candidates(primary))
            pending = {first: primary}
            try:
                if not (await asyncio.wait((first,), timeout=_HEDGE_DELAY))[0]:
                    pending[asyncio.create_task(candidates(order[index]))] = order[index]
                    index += 1
                while pending:
                    done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    task = next(t for t in pending if t in done)
                    name = pending.pop(task)
                    yield name, task.result(), len(order) - index + len(pending)
            finally:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

    def _recent(self, query: str) -> set[str]:
        history = self._image_history.get(query)
        now = time.monotonic()
        while history and now - history[0][1] >= _REPEAT_WINDOW:
            history.popleft()
        return {url for url, _ in history or ()}

    async def _find(self, query: str) -> ImageSearchOutcome:
        had_results = False
        attempted: set[str] = set()
        budget = float(_DOWNLOAD_BUDGET)
        reserved = self._inflight_urls.setdefault(query, _Reservations())
        async with aclosing(self._candidate_sets(query)) as engines:
            async for name, urls, later in engines:
                if not urls:
                    continue
                had_results = True
                # 每家后续引擎至少留一次下载机会。各引擎共用总下载时限和尝试次数。
                limit = IMAGE_CANDIDATE_BATCH_SIZE - len(attempted) - later
                while limit > 0 and budget > 0 and not self._closed:
                    excluded = attempted | self._recent(query)
                    available = [url for url in urls if url not in excluded]
                    candidates = [url for url in available if url not in reserved.urls]
                    if not candidates:
                        if not available:
                            break
                        reserved.released.clear()
                        await reserved.released.wait()
                        continue
                    random.shuffle(candidates)
                    selected = candidates[:1]
                    reserved.urls.add(selected[0])
                    try:
                        # 先给同时到达的相同查询各预留一张，再预留剩余候选做竞速。
                        await asyncio.sleep(0)
                        blocked = reserved.urls | self._recent(query)
                        extra = [url for url in candidates[1:] if url not in blocked][:limit - 1]
                        reserved.urls.update(extra)
                        selected.extend(extra)
                        attempted.update(selected)
                        start = time.monotonic()
                        async with asyncio.timeout(budget):
                            result = await self._race(selected)
                        budget -= time.monotonic() - start
                        if result is None:
                            self._candidates.pop((name, query))
                            break
                        b64, url, mime = result
                        history = self._image_history.get(query) or deque(maxlen=self._history_size)
                        history.append((url, time.monotonic()))
                        self._image_history.put(query, history)
                        return ImageSearchOutcome("ok", b64, url, mime, name)
                    finally:
                        reserved.urls.difference_update(selected)
                        reserved.released.set()
                if len(attempted) >= IMAGE_CANDIDATE_BATCH_SIZE or budget <= 0:
                    break
        if attempted:
            return ImageSearchOutcome("all_failed")
        return ImageSearchOutcome("no_unique" if had_results else "no_results")

    async def _load_candidates(self, name: str, query: str) -> tuple[str, ...]:
        limit = image_candidate_limit(self._backend.max_results)
        try:
            provider = self._chain.get_optional_engine(name)
            if provider is None or (ENGINE_SPECS[name].requires_key and not provider.has_api_keys()):
                return ()
            engine: ImageSearchEngine = provider
            async with asyncio.timeout(min(8, self._backend.timeout)):
                rows = await engine.search_images(query, limit)
        except Exception as exc:  # noqa: BLE001 - 隔离第三方引擎故障，异常可能含代理凭据。
            logger.warning("%s 图片搜索失败：%s", name, type(exc).__name__)
            return ()
        urls: dict[str, None] = {}
        for row in rows:
            url = row.get("image", "")
            if len(url) <= 4096 and is_http_url(url):
                urls[url] = None
                if len(urls) >= limit:
                    break
        return tuple(urls)

    async def _download(self, url: str) -> tuple[str, str, str] | None:
        try:
            async with self._downloads, asyncio.timeout(5):
                response = await fetch_public_resource(
                    url, proxy=self._backend.proxy, timeout=min(self._backend.content_timeout, 5),
                    max_bytes=MAX_IMAGE_BYTES, image_only=True, pool=self._fetch_pool,
                    **({"user_agent": random.choice(self._backend.user_agents)} if self._backend.user_agents else {}),
                )
                async with self._decodes:
                    encoded, mime = await run_worker(encode_image, response.body, workers=self._workers)
                del response
                return encoded, url, mime
        except (OSError, ValueError) as exc:
            logger.debug("跳过不可用的候选图片：%s", type(exc).__name__)
            return None

    async def _race(self, candidates: list[str]) -> tuple[str, str, str] | None:
        remaining = deque(candidates)
        delay = _STALL_DELAY
        active: list[asyncio.Task[tuple[str, str, str] | None]] = []
        try:
            while active or remaining:
                while remaining and len(active) < 3:
                    active.append(asyncio.create_task(self._download(remaining.popleft())))
                done, _ = await asyncio.wait(
                    active, timeout=delay if remaining else None, return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    # 只有有空余配额时才轮换第三路。前两路保留完整的单图时限。
                    if self._downloads.locked():
                        continue
                    # 只快速换掉第一条阻塞的链接，给后续候选留出跨站建连和传输时间。
                    delay = _REPLACEMENT_DELAY
                    stalled = active.pop()
                    stalled.cancel()
                    await asyncio.gather(stalled, return_exceptions=True)
                    continue
                for task in done:
                    active.remove(task)
                    if result := task.result():
                        return result
        finally:
            for task in active:
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
        return None

    async def aclose(self) -> None:
        self._closed = True
        await self._candidates.aclose()
        await self._image_history.aclose()
