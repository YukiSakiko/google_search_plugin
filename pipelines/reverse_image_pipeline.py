"""反向以图搜图流水线（Google Lens → Yandex → Bing 自动降级）。

职责:
- 串联 Google Lens（Playwright 持久化目录 / Cookie 注入）与纯 HTTP 引擎（Yandex / Bing）
- 基于图片内容哈希做 TTL 缓存，避免群聊重复发同一表情包时反复请求搜索引擎
- 可选复用 ContentFetcher 对头部匹配页面补充网页正文
- 直接输出结构化 Markdown 结果给 MaiBot Planner，由 Planner 结合对话上下文总结，不额外消耗插件内部 LLM
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import time
from collections.abc import Awaitable
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from ..core.cache import AsyncTTLCache
from ..core.image_media import prepare_upload
from ..core.workers import run_worker
from ..search_engines.reverse_image import (
    BingVisualEngine,
    GoogleLensReverseEngine,
    ReverseImageMatch,
    ReverseImageOutput,
    YandexVisualEngine,
    compute_image_hash,
    deduplicate_matches,
)
from ..search_engines.reverse_image.browser_runtime import authenticated_profile, default_profile_path
from .public_fetch import MAX_IMAGE_BYTES, fetch_public_resource

if TYPE_CHECKING:
    from ..config import ReverseImageSection, SearchBackendSection
    from ..core.http import HttpTransport
    from ..core.workers import WorkerPool
    from .content_fetcher import ContentFetcher
    from .public_fetch import PublicFetchPool

logger = logging.getLogger(__name__)

_MAX_CACHE_ENTRIES = 128
_URL_CACHE_MAX_SECONDS = 60
_LINKS_ONLY_RETRIES = (15, 60, 120, 240, 480, 600)
_DEFAULT_PROFILE_DIR = Path(__file__).resolve().parent.parent / ".google_lens_profile"


class _CacheEntry(NamedTuple):
    text: str
    engine: str
    ttl: int


def _decode_image(data: str) -> bytes:
    if not data or len(data) > (MAX_IMAGE_BYTES + 2) // 3 * 4:
        raise ValueError("图片为空或超过 15 MiB")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("图片数据无效") from None


def _prepare(data: str | bytes) -> bytes:
    raw = _decode_image(data) if isinstance(data, str) else data
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("图片为空或超过 15 MiB")
    return prepare_upload(raw)


def _host_key(image_hash: str) -> str:
    return "host:" + compute_image_hash(image_hash.strip().encode())


def _lens_links_only(output: ReverseImageOutput) -> bool:
    return output.engine == "google_lens" and bool(output.matches) and not output.ai_overview.strip()


def _stage_limits(search_timeout: int, overview_wait_seconds: int = 6) -> tuple[int, int, int]:
    timeout = max(search_timeout, 10)
    # Lens: upload + navigation, up to 10s for first results, then the overview grace period.
    return 2 * max(timeout, 25) + 10 + overview_wait_seconds + 15, 2 * timeout + 3, timeout + 3


def reverse_rpc_budget(cfg: ReverseImageSection, backend: SearchBackendSection) -> int:
    lens, yandex, bing = _stage_limits(backend.timeout, cfg.google_lens_overview_wait_seconds)
    download = max(backend.content_timeout, 10)
    stages = (
        (lens if cfg.google_lens_enabled else 0)
        + (yandex if cfg.yandex_enabled else 0)
        + (bing if cfg.bing_enabled else 0)
    )
    return max(120, 15 + download + stages + (download if cfg.fetch_content else 0))


async def _run_stage(engine: str, seconds: int, call: Awaitable[ReverseImageOutput]) -> ReverseImageOutput:
    started = time.monotonic()
    try:
        async with asyncio.timeout(seconds):
            return await call
    except TimeoutError:
        return ReverseImageOutput(engine=engine, error=f"{engine} 超过 {seconds} 秒仍未完成")
    finally:
        logger.info("以图搜图阶段 engine=%s elapsed_ms=%.0f", engine, (time.monotonic() - started) * 1000)

_ENGINE_LABELS = {
    "google_lens": "Google Lens",
    "yandex": "Yandex Images",
    "bing": "Bing Visual Search",
    "yandex+bing": "Yandex Images + Bing Visual Search",
}


def _resolve_profile_dir(raw_profile_dir: str, cookies: str, default: Path = _DEFAULT_PROFILE_DIR) -> str:
    """显式目录和已完成登录的资料优先，其余仅填 Cookie 的部署使用无盘会话。"""
    cleaned = (raw_profile_dir or "").strip()
    if cleaned:
        return str(Path(cleaned).expanduser())
    if (cookies or "").strip() and not authenticated_profile(default):
        return ""
    return str(default)


def format_reverse_image_output(
    output: ReverseImageOutput,
    *,
    max_content_length: int = 800,
) -> str:
    """将反向搜图结果格式化为适合 MaiBot Planner 阅读的精简 Markdown。"""
    engine_label = _ENGINE_LABELS.get(output.engine, output.engine or "未知引擎")
    lines: list[str] = [f"【以图搜图结果】（来源：{engine_label}）"]

    if output.ai_overview.strip():
        overview = output.ai_overview.strip()
        if max_content_length > 0 and len(overview) > max_content_length * 2:
            overview = overview[: max_content_length * 2] + "..."
        lines.append("")
        lines.append("### Google AI 概览" if output.engine == "google_lens" else "### 参考概览")
        lines.append(overview)
    elif _lens_links_only(output):
        lines.extend(("", "本次未读取到 Google AI 概览，以下是关联网页。"))

    if output.tags:
        lines.append("")
        lines.append(f"### 识别标签\n{', '.join(output.tags[:8])}")

    if output.matches:
        lines.append("")
        lines.append("### 关联网页")
        for idx, match in enumerate(output.matches, start=1):
            source_suffix = f"（{match.source}）" if match.source else ""
            lines.append(f"{idx}. [{match.title}]({match.url}){source_suffix}")
            detail = (match.content or match.snippet or "").strip()
            if detail:
                if max_content_length > 0 and len(detail) > max_content_length:
                    detail = detail[:max_content_length] + "..."
                lines.append(f"   {detail}")

    lines.append("")
    lines.append("提示：如需深入了解某个关联网页的完整详情，可调用 web_search 并直接传入对应 URL。")
    return "\n".join(lines).strip()


class ReverseImagePipeline:
    """反向以图搜图流水线。"""

    def __init__(
        self,
        *,
        reverse_cfg: ReverseImageSection,
        backend_cfg: SearchBackendSection,
        content_fetcher: ContentFetcher | None = None,
        google_language: str = "zh-cn",
        data_dir: Path | None = None,
        transport: HttpTransport | None = None,
        fetch_pool: PublicFetchPool | None = None,
        workers: WorkerPool | None = None,
    ) -> None:
        self._cfg = reverse_cfg
        self._backend = backend_cfg
        self._fetcher = content_fetcher
        self._fetch_pool = fetch_pool
        self._workers = workers

        hl = self._normalize_hl(google_language)
        proxy = (backend_cfg.proxy or "").strip() or None
        timeout = max(int(backend_cfg.timeout or 20), 10)
        default_profile = default_profile_path(_DEFAULT_PROFILE_DIR.parent, data_dir)
        profile_dir = _resolve_profile_dir(
            reverse_cfg.google_lens_profile_dir,
            reverse_cfg.google_lens_cookies,
            default_profile,
        )

        self.google_lens = GoogleLensReverseEngine(
            enabled=bool(reverse_cfg.google_lens_enabled),
            proxy=proxy,
            timeout=max(timeout, 25),
            language=hl,
            cookies=reverse_cfg.google_lens_cookies,
            profile_dir=profile_dir,
            default_profile_dir=str(default_profile),
            headless=bool(reverse_cfg.google_lens_headless),
            browser_channel=reverse_cfg.google_lens_browser_channel,
            overview_wait_seconds=reverse_cfg.google_lens_overview_wait_seconds,
        )
        self.yandex = YandexVisualEngine(
            enabled=bool(reverse_cfg.yandex_enabled),
            proxy=proxy,
            timeout=timeout,
            language=hl,
            user_agent=backend_cfg.user_agents[0] if backend_cfg.user_agents else "",
            transport=transport,
            workers=workers,
        )
        self.bing = BingVisualEngine(
            enabled=bool(reverse_cfg.bing_enabled),
            proxy=proxy,
            timeout=timeout,
            language=hl,
            user_agent=backend_cfg.user_agents[0] if backend_cfg.user_agents else "",
            transport=transport,
            workers=workers,
        )

        self._image_cache = AsyncTTLCache[str, _CacheEntry](
            maxsize=_MAX_CACHE_ENTRIES, max_inflight=4, max_weight=4_000_000, weigh=lambda entry: len(entry.text),
        )
        self._url_alias_cache = AsyncTTLCache[str, str](maxsize=_MAX_CACHE_ENTRIES, ttl=_URL_CACHE_MAX_SECONDS)
        self._url_flights = AsyncTTLCache[str, _CacheEntry](maxsize=0, max_inflight=4)
        self._retry_counts = AsyncTTLCache[str, int](maxsize=_MAX_CACHE_ENTRIES, ttl=1200)
        self._last_engine = ContextVar[str]("reverse_image_engine", default="")
        self._slots = asyncio.Semaphore(4)

    @property
    def last_engine(self) -> str:
        return self._last_engine.get()

    @staticmethod
    def _normalize_hl(lang: str) -> str:
        cleaned = (lang or "zh-cn").strip()
        if "-" in cleaned:
            primary, region = cleaned.split("-", 1)
            return f"{primary.strip().lower()}-{region.strip().upper()}"
        return cleaned or "zh-CN"

    def get_cached_image(self, image_hash: str) -> str | None:
        """宿主二进制标识独立命名，命中时不读取或解码 base64 正文。"""
        if not image_hash.strip() or self._cfg.cache_ttl_seconds <= 0:
            return None
        entry = self._image_cache.get(_host_key(image_hash))
        return self._result(entry) if entry else None

    def _result(self, entry: _CacheEntry) -> str:
        self._last_engine.set(entry.engine)
        return entry.text

    def clear_cache(self) -> None:
        self._image_cache.clear()
        self._url_alias_cache.clear()
        self._retry_counts.clear()

    async def download_image_url(self, image_url: str) -> bytes:
        response = await fetch_public_resource(
            image_url, proxy=self._backend.proxy, timeout=max(int(self._backend.content_timeout or 10), 10),
            max_bytes=MAX_IMAGE_BYTES, image_only=True, pool=self._fetch_pool,
        )
        return response.body

    async def _enrich_with_content_fetcher(self, output: ReverseImageOutput) -> None:
        """可选：抓取前 2 个关联页面的正文片段补充到结果中。"""
        if not self._cfg.fetch_content or self._fetcher is None or not output.matches:
            return
        top_matches = output.matches[:2]
        excerpts = await asyncio.gather(
            *(self._fetcher.fetch_public_excerpt(m.url) for m in top_matches), return_exceptions=True
        )
        for match, excerpt in zip(top_matches, excerpts, strict=True):
            if isinstance(excerpt, str) and excerpt:
                match.content = excerpt

    async def search_raw(
        self,
        *,
        image_bytes: bytes | None = None,
        image_url: str = "",
    ) -> ReverseImageOutput:
        """按 Google Lens → Yandex → Bing 顺序执行以图搜图并返回原始结构。"""
        max_results = max(int(self._cfg.max_results or 8), 1)
        errors: list[str] = []
        lens_limit, yandex_limit, bing_limit = _stage_limits(
            self._backend.timeout, self._cfg.google_lens_overview_wait_seconds
        )
        attempted = 0

        # 1. Google Lens（优先）
        if self.google_lens.enabled and image_bytes:
            attempted += 1
            lens_out = await _run_stage(
                "google_lens", lens_limit, self.google_lens.search(image_bytes=image_bytes, max_results=max_results)
            )
            if lens_out.has_useful_data:
                self._last_engine.set("google_lens")
                return lens_out
            if lens_out.error:
                errors.append(f"Google Lens: {lens_out.error}")
            logger.info("Google Lens 未返回有效结果（captcha=%s），准备降级至纯 HTTP 引擎", lens_out.captcha_triggered)

        # 2. Yandex（纯 HTTP，免 Cookie；同时可产出临时公网图 URL 供 Bing 复用）
        yandex_out: ReverseImageOutput | None = None
        shared_image_url = (image_url or "").strip()
        if self.yandex.enabled and (image_bytes or shared_image_url):
            attempted += 1
            yandex_out = await _run_stage(
                "yandex", yandex_limit,
                self.yandex.search(image_bytes=image_bytes, image_url=shared_image_url, max_results=max_results),
            )
            if yandex_out.uploaded_image_url and not shared_image_url:
                shared_image_url = yandex_out.uploaded_image_url
            if yandex_out.has_useful_data and len(yandex_out.matches) >= 3:
                self._last_engine.set("yandex")
                return yandex_out
            if yandex_out.error:
                errors.append(f"Yandex: {yandex_out.error}")

        # 3. Bing Visual Search（纯 HTTP 兜底或补充，当 Yandex 结果不足 3 条时触发）
        bing_out: ReverseImageOutput | None = None
        if self.bing.enabled and shared_image_url:
            attempted += 1
            bing_out = await _run_stage(
                "bing", bing_limit, self.bing.search(image_url=shared_image_url, max_results=max_results)
            )
            if bing_out.error:
                errors.append(f"Bing: {bing_out.error}")

        # 合并 Yandex + Bing（保留 Yandex 高精度匹配在前，Bing 结果补充在后）
        combined_matches: list[ReverseImageMatch] = []
        tags: list[str] = []
        engines_used: list[str] = []
        if yandex_out and yandex_out.has_useful_data:
            combined_matches.extend(yandex_out.matches)
            tags.extend(yandex_out.tags)
            engines_used.append("yandex")
        if bing_out and bing_out.has_useful_data:
            combined_matches.extend(bing_out.matches)
            engines_used.append("bing")

        if combined_matches or tags:
            merged_engine = "+".join(engines_used)
            self._last_engine.set(merged_engine)
            return ReverseImageOutput(
                engine=merged_engine,
                matches=deduplicate_matches(combined_matches, max_results),
                tags=tags,
                uploaded_image_url=shared_image_url,
            )

        self._last_engine.set("")
        if attempted == 0:
            message = "没有可用于该图片的识图引擎。"
            if self.bing.enabled and not shared_image_url:
                message += "必应需要图片链接，聊天图片需先启用 Yandex 上传。"
            return ReverseImageOutput(engine="", error=message)
        return ReverseImageOutput(engine="", error="；".join(errors) if len(errors) == attempted else "")

    def _check_enabled(self) -> None:
        self._last_engine.set("")
        if not any(engine.enabled for engine in (self.google_lens, self.yandex, self.bing)):
            raise ValueError("没有启用的识图引擎。")

    async def _search_cached(
        self, key: str, data: str | bytes, image_url: str = "",
    ) -> _CacheEntry:
        async def load() -> _CacheEntry:
            nonlocal data
            async with self._slots:
                upload = await run_worker(_prepare, data, workers=self._workers)
                data = b""
                output = await self.search_raw(image_bytes=upload, image_url=image_url)
                del upload
                if not output.has_useful_data:
                    if output.error:
                        raise ValueError(output.error)
                    return _CacheEntry("已完成以图搜图，但没有找到关联网页或识别信息。", "", 0)

                await self._enrich_with_content_fetcher(output)
                text = format_reverse_image_output(
                    output, max_content_length=min(self._backend.max_content_length or 800, 1200),
                )
                ttl = self._cfg.cache_ttl_seconds
                if ttl > 0 and _lens_links_only(output):
                    attempts = self._retry_counts.get(key) or 0
                    ttl = min(ttl, _LINKS_ONLY_RETRIES[attempts])
                    self._retry_counts.put(key, min(attempts + 1, len(_LINKS_ONLY_RETRIES) - 1))
                else:
                    self._retry_counts.pop(key)
                return _CacheEntry(text, output.engine, ttl)

        return await self._image_cache.get_or_create(key, load, ttl=lambda entry: entry.ttl)

    async def run_from_base64(self, raw_b64: str, image_hash: str = "") -> str:
        """有宿主标识时合并解码、校验和远程搜索。"""
        self._check_enabled()
        if image_hash.strip():
            request = self._search_cached(_host_key(image_hash), raw_b64)
            del raw_b64
            return self._result(await request)
        async with self._slots:
            raw = await run_worker(_decode_image, raw_b64, workers=self._workers)
        del raw_b64
        return await self.run(image_bytes=raw)

    async def _search_url(self, url: str) -> _CacheEntry:
        alias = compute_image_hash(url.encode())
        key = self._url_alias_cache.get(alias)
        if key and (entry := self._image_cache.get(key)):
            return entry

        async def load() -> _CacheEntry:
            async with self._slots:
                image = await self.download_image_url(url)
                if not image or len(image) > MAX_IMAGE_BYTES:
                    raise ValueError("图片为空或超过 15 MiB")
                digest = await run_worker(compute_image_hash, image, workers=self._workers)
            key = "image:" + digest
            request = self._search_cached(key, image, url)
            del image
            entry = await request
            if entry.ttl > 0:
                self._url_alias_cache.put(alias, key, ttl=min(_URL_CACHE_MAX_SECONDS, entry.ttl))
            return entry

        return await self._url_flights.get_or_create(alias, load)

    async def run(
        self, *, image_bytes: bytes | None = None, image_url: str = "", image_hash: str = "",
    ) -> str:
        self._check_enabled()
        cleaned_url = image_url.strip()
        if image_bytes is not None and cleaned_url:
            raise ValueError("聊天图片和图片链接只能选一个")
        if cleaned_url:
            return self._result(await self._search_url(cleaned_url))
        if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("图片为空或超过 15 MiB")
        if image_hash.strip():
            key = _host_key(image_hash)
        else:
            key = "image:" + await run_worker(compute_image_hash, image_bytes, workers=self._workers)
        request = self._search_cached(key, image_bytes)
        del image_bytes
        return self._result(await request)

    async def aclose(self) -> None:
        await self._url_flights.aclose()
        await self._image_cache.aclose()
        await self._url_alias_cache.aclose()
        await self._retry_counts.aclose()
        await asyncio.gather(self.google_lens.aclose(), self.yandex.aclose(), self.bing.aclose())
