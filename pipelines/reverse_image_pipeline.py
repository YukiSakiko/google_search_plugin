"""反向以图搜图流水线（Google Lens → Yandex → Bing 自动降级）。

职责:
- 串联 Google Lens 和独立的 Yandex、Bing Visual Search HTTP 识图
- 基于图片内容哈希做 TTL 缓存，避免群聊重复发同一表情包时反复请求搜索引擎
- 可选复用 ContentFetcher 对头部匹配页面补充网页正文
- 直接输出结构化 Markdown 结果给 MaiBot Planner，由 Planner 结合对话上下文总结，不额外消耗插件内部 LLM
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import urlsplit
import asyncio
import binascii
import logging
import random
import time

from ..core.cache import AsyncTTLCache
from ..core.google_common import normalize_google_language
from ..core.image_media import decode_base64, prepare_upload, verify_image_data
from ..core.workers import run_worker
from ..search_engines.reverse_image.base import ReverseImageOutput, compute_image_hash, deduplicate_matches
from ..search_engines.reverse_image.browser_runtime import authenticated_profile, default_profile_path
from .public_fetch import MAX_IMAGE_BYTES, PublicResource, fetch_public_resource

if TYPE_CHECKING:
    from ..config import ReverseImageSection, SearchBackendSection
    from ..core.http import HttpTransport
    from ..core.workers import WorkerPool
    from ..search_engines.reverse_image import BingVisualEngine, GoogleLensReverseEngine, YandexVisualEngine
    from ..search_engines.reverse_image.base import ReverseImageEngine
    from .content_fetcher import ContentFetcher
    from .public_fetch import PublicFetchPool

logger = logging.getLogger(__name__)

_MAX_CACHE_ENTRIES = 128
_ENGINE_ORDER = ("google_lens", "yandex", "bing")
_LENS_HEDGE_DELAY = 7.0
_URL_CACHE_MAX_SECONDS = 60
_LENS_RETRIES = (60, 120, 240, 480, 600)
_BING_RETRIES = (15, *_LENS_RETRIES)
_DEFAULT_PROFILE_DIR = Path(__file__).resolve().parent.parent / ".google_lens_profile"


class ReverseSearchOutcome(NamedTuple):
    text: str
    engine: str
    ttl: int
    from_cache: bool = False


class _PreparedImage(NamedTuple):
    key: str
    upload: bytes


class _UrlAlias(NamedTuple):
    key: str
    etag: str
    last_modified: str
    fresh_until: float
    cache_control: str


def _freshness(cache_control: str) -> int | None:
    """链接可能随时换图，服务端指定更短的有效期时优先遵守。"""
    seconds = _URL_CACHE_MAX_SECONDS
    for item in cache_control.lower().split(","):
        name, _, value = item.strip().partition("=")
        if name == "no-store":
            return None
        if name == "no-cache":
            seconds = 0
        if name == "max-age":
            try:
                seconds = min(seconds, max(0, int(value.strip('"'))))
            except ValueError:
                seconds = 0
    return seconds


def _decode_image(data: str) -> bytes:
    if not data or len(data) > (MAX_IMAGE_BYTES + 2) // 3 * 4:
        raise ValueError("图片为空或超过 15 MiB")
    try:
        return decode_base64(data)
    except (binascii.Error, ValueError):
        pass
    raise ValueError("图片数据无效") from None


def _prepare(data: str | bytes, key: str = "", *, need_upload: bool = True) -> _PreparedImage:
    raw = _decode_image(data) if isinstance(data, str) else data
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("图片为空或超过 15 MiB")
    key = key or "image:" + compute_image_hash(raw)
    if not need_upload:
        verify_image_data(raw)
        return _PreparedImage(key, b"")
    return _PreparedImage(key, prepare_upload(raw))


def _shareable_url(url: str) -> str:
    """不向服务商转发带查询参数或临时凭据的地址，改为上传本地校验后的图片。"""
    parts = urlsplit(url)
    return "" if parts.query or parts.fragment or parts.username is not None else url


def _host_key(image_hash: str) -> str:
    return "host:" + compute_image_hash(image_hash.strip().encode())


def _lens_links_only(output: ReverseImageOutput) -> bool:
    return output.engine == "google_lens" and bool(output.matches) and not output.ai_overview.strip()


def _bing_label_only(output: ReverseImageOutput) -> bool:
    return output.engine == "bing" and bool(output.tags) and not output.matches and not output.ai_overview.strip()


def _stage_limits(search_timeout: int, overview_wait_seconds: int = 6) -> tuple[int, int, int]:
    timeout = max(1, search_timeout or 20)
    return min(30, timeout + overview_wait_seconds), min(15, timeout), min(10, timeout)


def reverse_rpc_budget(cfg: ReverseImageSection, backend: SearchBackendSection) -> int:
    stages = _stage_limits(backend.timeout, cfg.google_lens_overview_wait_seconds)
    enabled = (cfg.google_lens_enabled, cfg.yandex_enabled, cfg.bing_enabled)
    download = min(backend.content_timeout, 8)
    enrich = min(backend.content_timeout, 4) if cfg.fetch_content else 0
    # 另留出解码、宿主解析消息和返回 RPC 的余量。
    return min(60, 5 + download + enrich + sum(value for value, on in zip(stages, enabled, strict=True) if on))


async def _run_stage(engine: str, seconds: int, call: Awaitable[ReverseImageOutput]) -> ReverseImageOutput:
    started = time.monotonic()
    try:
        async with asyncio.timeout(seconds):
            return await call
    except TimeoutError:
        return ReverseImageOutput(engine=engine, error=f"{engine} 超过 {seconds} 秒仍未完成")
    except Exception as exc:  # noqa: BLE001 - 个别引擎的异常不得中断降级或泄露请求参数。
        logger.warning("识图引擎 %s 异常：%s", engine, type(exc).__name__)
        return ReverseImageOutput(engine=engine, error="服务暂不可用")
    finally:
        logger.info("以图搜图阶段 engine=%s elapsed_ms=%.0f", engine, (time.monotonic() - started) * 1000)


def _sufficient(output: ReverseImageOutput, target: int) -> bool:
    return output.has_useful_data and (output.engine == "google_lens" or len(output.matches) >= target)


async def _run_pair(
    run: Callable[[int], Coroutine[Any, Any, ReverseImageOutput]], index: int, delay: float, target: int,
) -> tuple[list[ReverseImageOutput], int]:
    """仅显式开启并行降级时调用。首个完整结果可结束另一请求，部分结果按原顺序合并。"""
    async with asyncio.TaskGroup() as tasks:
        first = tasks.create_task(run(index))
        if delay and (await asyncio.wait((first,), timeout=delay))[0]:
            return [first.result()], 1
        second = tasks.create_task(run(index + 1))
        done, _ = await asyncio.wait((first, second), return_when=asyncio.FIRST_COMPLETED)
        for candidate, other in ((first, second), (second, first)):
            if candidate in done and _sufficient(candidate.result(), target):
                other.cancel()
                return [candidate.result()], 2
        return [await first, await second], 2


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
        heading = "必应推测的检索词" if output.engine == "bing" else "识别标签"
        lines.append(f"### {heading}\n{', '.join(output.tags[:8])}")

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
        lines.append("如需了解某个关联网页，可调用 web_search 并传入该链接。")
    elif _bing_label_only(output):
        lines.extend(("", "未取得本次识图的来源网页，检索词只能作为线索。"))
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

        self._data_dir = data_dir
        self._transport = transport
        self._language = normalize_google_language(google_language)
        self._proxy = backend_cfg.proxy or None
        self._enabled = tuple(name for name in _ENGINE_ORDER if getattr(reverse_cfg, f"{name}_enabled"))
        self._failed: set[str] = set()
        self._budget = reverse_rpc_budget(reverse_cfg, backend_cfg)
        self._image_cache = AsyncTTLCache[str, ReverseSearchOutcome](
            maxsize=_MAX_CACHE_ENTRIES, max_inflight=4, max_weight=4_000_000, weigh=lambda entry: len(entry.text),
        )
        self._url_alias_cache = AsyncTTLCache[str, _UrlAlias](maxsize=_MAX_CACHE_ENTRIES)
        self._url_flights = AsyncTTLCache[str, ReverseSearchOutcome](maxsize=0, max_inflight=4)
        self._retry_counts = AsyncTTLCache[str, int](maxsize=_MAX_CACHE_ENTRIES, ttl=1200)
        self._slots = asyncio.Semaphore(4)

    @cached_property
    def _profiles(self) -> tuple[str, str]:
        default = default_profile_path(_DEFAULT_PROFILE_DIR.parent, self._data_dir)
        profile = _resolve_profile_dir(self._cfg.google_lens_profile_dir, self._cfg.google_lens_cookies, default)
        return profile, str(default)

    async def get_lens(self) -> GoogleLensReverseEngine:
        if "google_lens" not in vars(self) and "_profiles" not in vars(self):
            await run_worker(lambda: self._profiles, workers=self._workers)
        return self.google_lens

    @cached_property
    def google_lens(self) -> GoogleLensReverseEngine:
        from ..search_engines.reverse_image.google_lens import GoogleLensReverseEngine

        profile, default = self._profiles
        return GoogleLensReverseEngine(
            enabled=self._cfg.google_lens_enabled, proxy=self._proxy,
            timeout=_stage_limits(self._backend.timeout, self._cfg.google_lens_overview_wait_seconds)[0],
            language=self._language, cookies=self._cfg.google_lens_cookies,
            profile_dir=profile, default_profile_dir=default,
            headless=self._cfg.google_lens_headless,
            browser_channel=self._cfg.google_lens_browser_channel,
            overview_wait_seconds=self._cfg.google_lens_overview_wait_seconds,
        )

    @cached_property
    def yandex(self) -> YandexVisualEngine:
        from ..search_engines.reverse_image.yandex_visual import YandexVisualEngine

        return YandexVisualEngine(
            enabled=self._cfg.yandex_enabled, proxy=self._proxy, timeout=_stage_limits(self._backend.timeout)[1],
            language=self._language, user_agent=random.choice(self._backend.user_agents) if self._backend.user_agents else "",
            transport=self._transport, workers=self._workers,
        )

    @cached_property
    def bing(self) -> BingVisualEngine:
        from ..search_engines.reverse_image.bing_visual import BingVisualEngine

        return BingVisualEngine(
            enabled=self._cfg.bing_enabled, proxy=self._proxy, timeout=_stage_limits(self._backend.timeout)[2],
            language=self._language, user_agent=random.choice(self._backend.user_agents) if self._backend.user_agents else "",
            workers=self._workers,
        )

    def get_cached_image(self, image_hash: str) -> str | None:
        """宿主二进制标识独立命名，命中时不读取或解码 base64 正文。"""
        if not image_hash.strip() or self._cfg.cache_ttl_seconds <= 0:
            return None
        outcome = self.cached_outcome(_host_key(image_hash))
        return outcome.text if outcome else None

    def cached_outcome(self, key: str) -> ReverseSearchOutcome | None:
        entry = self._image_cache.get(key)
        return entry._replace(from_cache=True) if entry else None

    def clear_cache(self) -> None:
        self._image_cache.clear()
        self._url_alias_cache.clear()
        self._retry_counts.clear()

    async def download_image_url(self, image_url: str, previous: _UrlAlias | None = None) -> PublicResource:
        return await fetch_public_resource(
            image_url, proxy=self._backend.proxy, timeout=min(self._backend.content_timeout, 8),
            max_bytes=MAX_IMAGE_BYTES, image_only=True, pool=self._fetch_pool,
            etag=previous.etag if previous else "", last_modified=previous.last_modified if previous else "",
            **({"user_agent": random.choice(self._backend.user_agents)} if self._backend.user_agents else {}),
        )

    async def _enrich_with_content_fetcher(self, output: ReverseImageOutput) -> None:
        """可选：抓取前 2 个关联页面的正文片段补充到结果中。"""
        if not self._cfg.fetch_content or self._fetcher is None or not output.matches:
            return
        top_matches = output.matches[:2]
        try:
            async with asyncio.timeout(min(self._backend.content_timeout, 4)):
                excerpts = await asyncio.gather(
                    *(self._fetcher.fetch_public_excerpt(m.url) for m in top_matches), return_exceptions=True
                )
        except TimeoutError:
            return
        for match, excerpt in zip(top_matches, excerpts, strict=True):
            if isinstance(excerpt, str) and excerpt:
                match.content = excerpt

    async def _search_engine(
        self, name: str, image_bytes: bytes | None, image_url: str,
    ) -> ReverseImageOutput:
        try:
            engine: ReverseImageEngine = await self.get_lens() if name == "google_lens" else getattr(self, name)
        except Exception as exc:  # noqa: BLE001 - 构造失败只停用该引擎，错误中可能带有代理凭据。
            self._failed.add(name)
            logger.warning("识图引擎 %s 初始化失败：%s", name, type(exc).__name__)
            return ReverseImageOutput(engine=name, error="识图引擎初始化失败")
        source = "" if name == "google_lens" else image_url
        return await engine.search(
            image_bytes=None if source else image_bytes, image_url=source, max_results=self._cfg.max_results,
        )

    async def search_raw(
        self,
        *,
        image_bytes: bytes | None = None,
        image_url: str = "",
    ) -> ReverseImageOutput:
        """默认仅在上游结果不足时降级。并行模式也不转发带签名的链接。"""
        limits = _stage_limits(self._backend.timeout, self._cfg.google_lens_overview_wait_seconds)
        stages = [
            (name, cap) for name, cap in zip(_ENGINE_ORDER, limits, strict=True)
            if name in self._enabled and name not in self._failed and (image_bytes or (image_url and name != "google_lens"))
        ]
        if not stages:
            return ReverseImageOutput(engine="", error="没有可用于该图片的识图引擎。")
        max_results = self._cfg.max_results
        errors: list[str] = []
        useful: list[ReverseImageOutput] = []
        public_url = _shareable_url(image_url)
        download = min(self._backend.content_timeout, 8) if image_url else 0
        deadline = time.monotonic() + 60 - 5 - download
        if self._cfg.fetch_content:
            deadline -= min(self._backend.content_timeout, 4)
        async def run(index: int) -> ReverseImageOutput:
            name, cap = stages[index]
            reserve = sum(min(5, later_cap) for _, later_cap in stages[index + 1:])
            available = max(0, int(deadline - time.monotonic()) - reserve)
            return await _run_stage(name, min(cap, available), self._search_engine(name, image_bytes, public_url))

        target = min(3, max_results)
        index = 0
        while index < len(stages):
            pair = tuple(name for name, _ in stages[index:index + 2])
            if self._cfg.parallel_fallback and pair == ("google_lens", "yandex"):
                outputs, used = await _run_pair(run, index, _LENS_HEDGE_DELAY, target)
            elif self._cfg.parallel_fallback and public_url and pair == ("yandex", "bing"):
                outputs, used = await _run_pair(run, index, 0, target)
            else:
                outputs, used = [await run(index)], 1
            index += used
            for output in outputs:
                if _sufficient(output, target) and (not useful or output.engine == "google_lens"):
                    return output
                if output.has_useful_data:
                    useful.append(output)
                elif output.error:
                    errors.append(f"{_ENGINE_LABELS[output.engine]}: {output.error}")

        if not useful:
            return ReverseImageOutput(engine="", error="；".join(errors) if len(errors) == len(stages) else "")
        if len(useful) == 1:
            return useful[0]
        return ReverseImageOutput(
            engine="+".join(item.engine for item in useful),
            matches=deduplicate_matches([match for item in useful for match in item.matches], max_results),
            tags=list(dict.fromkeys(tag for item in useful for tag in item.tags))[:8],
        )

    def _check_enabled(self) -> None:
        if not self._cfg.enabled or not any(name not in self._failed for name in self._enabled):
            raise ValueError("没有启用的识图引擎。")

    def _search_cached(
        self, key: str, data: str | bytes | _PreparedImage, image_url: str = "",
    ) -> Awaitable[ReverseSearchOutcome]:
        async def load() -> ReverseSearchOutcome:
            nonlocal data
            async with self._slots:
                if not isinstance(data, _PreparedImage):
                    data = await run_worker(_prepare, data, key, workers=self._workers)
                upload = data.upload
                data = b""
                output = await self.search_raw(image_bytes=upload, image_url=image_url)
                del upload
                if not output.has_useful_data:
                    if output.error:
                        raise ValueError(output.error)
                    return ReverseSearchOutcome("已完成以图搜图，但没有找到关联网页或识别信息。", "", 0)

                await self._enrich_with_content_fetcher(output)
                text = format_reverse_image_output(
                    output, max_content_length=min(self._backend.max_content_length or 800, 1200),
                )
                ttl = self._cfg.cache_ttl_seconds
                partial = _lens_links_only(output) or _bing_label_only(output)
                if ttl > 0 and partial:
                    retries = _LENS_RETRIES if output.engine == "google_lens" else _BING_RETRIES
                    attempts = min(self._retry_counts.get(key) or 0, len(retries) - 1)
                    ttl = min(ttl, retries[attempts])
                    self._retry_counts.put(key, attempts + 1)
                else:
                    self._retry_counts.pop(key)
                return ReverseSearchOutcome(text, output.engine, ttl)

        if cached := self.cached_outcome(key):
            async def hit() -> ReverseSearchOutcome:
                return cached

            return hit()
        return self._image_cache.get_or_create(key, load, ttl=lambda entry: entry.ttl)

    async def _search_by_content(self, data: str | bytes) -> ReverseSearchOutcome:
        async with self._slots:
            prepared = await run_worker(_prepare, data, workers=self._workers)
        del data
        request = self._search_cached(prepared.key, prepared)
        del prepared
        return await request

    async def _bounded_result(self, request: Awaitable[ReverseSearchOutcome]) -> ReverseSearchOutcome:
        try:
            async with asyncio.timeout(self._budget - 2):
                return await request
        except TimeoutError:
            raise ValueError("以图搜图超时，请稍后重试。") from None

    async def run_from_base64(self, raw_b64: str, image_hash: str = "") -> str:
        """有宿主标识时合并解码、校验和远程搜索。"""
        self._check_enabled()
        if image_hash.strip():
            request = self._search_cached(_host_key(image_hash), raw_b64)
        else:
            request = self._search_by_content(raw_b64)
        del raw_b64
        return (await self._bounded_result(request)).text

    def _remember_url(
        self, alias: str, key: str, ttl: int, response: PublicResource, previous: _UrlAlias | None = None,
    ) -> None:
        control = response.cache_control or (previous.cache_control if previous else "")
        seconds = _freshness(control)
        self._url_alias_cache.pop(alias)
        if seconds is None or ttl <= 0:
            return
        etag = response.etag or (previous.etag if previous else "")
        modified = response.last_modified or (previous.last_modified if previous else "")
        self._url_alias_cache.put(
            alias, _UrlAlias(key, etag, modified, time.monotonic() + seconds, control),
            ttl=ttl if etag or modified else min(ttl, seconds),
        )

    async def _search_url(self, url: str) -> ReverseSearchOutcome:
        alias = compute_image_hash(url.encode())
        previous = self._url_alias_cache.get(alias)
        if previous:
            # 结果自身的有效期仍以原图哈希为准，别名不能延长仅链接结果的重试时间。
            entry = self.cached_outcome(previous.key)
            if entry is None:
                previous = None
            elif previous.fresh_until > time.monotonic():
                return entry

        async def load() -> ReverseSearchOutcome:
            async with self._slots:
                response = await self.download_image_url(url, previous)
                if response.not_modified and previous:
                    if cached := self.cached_outcome(previous.key):
                        self._remember_url(alias, previous.key, cached.ttl, response, previous)
                        return cached
                    # 条件请求期间结果已经过期或被淘汰，需取回图片后重新识图。
                    response = await self.download_image_url(url)
                self._url_alias_cache.pop(alias)
                upload = "google_lens" in self._enabled or not _shareable_url(url)
                prepared = await run_worker(_prepare, response.body, need_upload=upload, workers=self._workers)
            metadata = replace(response, body=b"")
            del response
            key = prepared.key
            request = self._search_cached(key, prepared, url)
            del prepared
            entry = await request
            self._remember_url(alias, key, entry.ttl, metadata)
            return entry

        return await self._url_flights.get_or_create(alias, load)

    async def run(
        self, *, image_bytes: bytes | None = None, image_url: str = "", image_hash: str = "",
    ) -> str:
        request = self.run_outcome(image_bytes=image_bytes, image_url=image_url, image_hash=image_hash)
        del image_bytes
        return (await request).text

    async def run_outcome(
        self, *, image_bytes: bytes | None = None, image_url: str = "", image_hash: str = "",
    ) -> ReverseSearchOutcome:
        self._check_enabled()
        cleaned_url = image_url.strip()
        if image_bytes is not None and cleaned_url:
            raise ValueError("聊天图片和图片链接只能选一个")
        if cleaned_url:
            return await self._bounded_result(self._search_url(cleaned_url))
        if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("图片为空或超过 15 MiB")
        if image_hash.strip():
            request = self._search_cached(_host_key(image_hash), image_bytes)
        else:
            request = self._search_by_content(image_bytes)
        del image_bytes
        return await self._bounded_result(request)

    async def aclose(self) -> None:
        await self._url_flights.aclose()
        await self._image_cache.aclose()
        await self._url_alias_cache.aclose()
        await self._retry_counts.aclose()
        await asyncio.gather(*(vars(self)[name].aclose() for name in _ENGINE_ORDER if name in vars(self)))
