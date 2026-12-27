"""插件实例的资源归属、按需装配和热更新。"""

from __future__ import annotations

from collections import deque
from functools import cached_property, partial
from typing import TYPE_CHECKING
import asyncio
import logging

from ..pipelines.engine_chain import EngineChain
from ..pipelines.llm_runner import LLMRunner
from ..pipelines.public_fetch import PublicFetchPool
from ..pipelines.search_pipeline import SearchPipeline
from ..pipelines.url_pipeline import UrlPipeline
from .cache import AsyncTTLCache
from .http import HttpTransport
from .workers import WorkerPool

if TYPE_CHECKING:
    from maibot_sdk import PluginContext

    from ..config import GoogleSearchPluginConfig
    from ..pipelines.content_fetcher import ContentFetcher
    from ..pipelines.image_search_pipeline import ImageSearchPipeline
    from ..pipelines.reverse_image_pipeline import ReverseImagePipeline
    from ..translators import NbnhhshTranslator

logger = logging.getLogger(__name__)


class _BotName:
    def __init__(self, ctx: PluginContext) -> None:
        self._ctx = ctx
        self.cache = AsyncTTLCache[str, str](maxsize=1, ttl=300)

    async def __call__(self) -> str:
        async def read() -> str:
            try:
                async with asyncio.timeout(3):
                    value = await self._ctx.config.get("bot.nickname", "")
            except (RuntimeError, OSError, AttributeError, ValueError) as exc:
                logger.debug("读取机器人昵称失败 (%s)", type(exc).__name__)
                return ""
            return value.strip() if isinstance(value, str) else ""

        return await self.cache.get_or_create("nickname", read) or "机器人"

    async def aclose(self) -> None:
        await self.cache.aclose()


class PluginRuntime:
    """每次配置更新创建一个快照，复用配置未受影响的管线和资源。"""

    def __init__(
        self, ctx: PluginContext, config: GoogleSearchPluginConfig, previous: PluginRuntime | None = None
    ) -> None:
        self.ctx = ctx
        self.config = cfg = config.model_copy(deep=True)
        self._active: set[asyncio.Task] = set()
        self._closed_resources: set[str] = set()
        self._idle = asyncio.Event()
        self._idle.set()
        old = previous.config if previous else None
        backend = cfg.search_backend
        same_proxy = bool(old and old.search_backend.proxy == backend.proxy)
        same_public = bool(same_proxy and old.search_backend.strict_proxy_pinning == backend.strict_proxy_pinning)
        same_engines = bool(
            old and old.engines == cfg.engines and old.search_backend == backend
            and old.models.llm_timeout_seconds == cfg.models.llm_timeout_seconds
        )

        self.workers = previous.workers if previous else WorkerPool()
        self.transport = previous.transport if previous and same_proxy else HttpTransport()
        self.fetch_pool = (
            previous.fetch_pool if previous and same_public else PublicFetchPool(
                proxy=backend.proxy or None, strict_proxy_pinning=backend.strict_proxy_pinning
            )
        )
        self.bot_name = previous.bot_name if previous else _BotName(ctx)
        self.chain = (
            previous.chain
            if previous and same_engines
            else EngineChain(
                cfg.engines, backend, transport=self.transport, workers=self.workers,
                llm_timeout_seconds=cfg.models.llm_timeout_seconds,
            )
        )
        if previous and old:
            self._reuse(previous, same_proxy, same_engines)

    def _reuse(self, previous: PluginRuntime, same_proxy: bool, same_engines: bool) -> None:
        old, cfg = previous.config, self.config
        backend = cfg.search_backend
        old_backend = old.search_backend
        same_fetch = (
            same_proxy
            and self.fetch_pool is previous.fetch_pool
            and old_backend.zhihu_cookies == backend.zhihu_cookies
            and old_backend.user_agents == backend.user_agents
            and old_backend.content_timeout == backend.content_timeout
            and old_backend.max_content_length == backend.max_content_length
            and (same_engines or not (cfg.engines.you_contents_enabled and cfg.engines.you_api_keys))
            and all(
                getattr(old.engines, key) == getattr(cfg.engines, key)
                for key in ("you_api_keys", "you_contents_enabled", "you_contents_format", "you_contents_force")
            )
        )
        same_reverse = (
            old.reverse_image == cfg.reverse_image
            and old.engines.google_language == cfg.engines.google_language
            and self.fetch_pool is previous.fetch_pool
            and old_backend.user_agents == backend.user_agents
            and old_backend.timeout == backend.timeout
            and old_backend.content_timeout == backend.content_timeout
            and old_backend.max_content_length == backend.max_content_length
            and (not cfg.reverse_image.fetch_content or same_fetch)
        )
        reuse = {
            "translator": same_proxy and old.translation == cfg.translation,
            "fetcher": same_fetch,
            "images": same_engines and old.actions == cfg.actions,
            "reverse": same_reverse,
            "search": same_engines and old.models == cfg.models,
            "url": same_fetch and old.models == cfg.models,
        }
        for name, keep in reuse.items():
            if keep and name in vars(previous):
                setattr(self, name, vars(previous)[name])

    @cached_property
    def fetcher(self) -> ContentFetcher:
        from ..pipelines.content_fetcher import ContentFetcher
        from ..pipelines.zhihu_extractor import ZhihuExtractor

        backend = self.config.search_backend
        engines = self.config.engines
        return ContentFetcher(
            backend_cfg=backend,
            engines_cfg=engines,
            you_contents_factory=(
                partial(self.chain.get_optional_engine, "you_contents")
                if engines.you_contents_enabled and engines.you_api_keys else None
            ),
            zhihu_extractor=ZhihuExtractor(
                zhihu_cookies=backend.zhihu_cookies,
                content_timeout=backend.content_timeout,
                max_content_length=backend.max_content_length or 50_000,
                proxy=backend.proxy,
                workers=self.workers,
            ),
            workers=self.workers,
            fetch_pool=self.fetch_pool,
        )

    @cached_property
    def search(self) -> SearchPipeline:
        return SearchPipeline(
            backend_cfg=self.config.search_backend,
            engine_chain=self.chain,
            content_fetcher=self.fetcher,
            llm_runner=LLMRunner(self.ctx, self.config.models),
            resolve_bot_name=self.bot_name,
        )

    @cached_property
    def url(self) -> UrlPipeline:
        return UrlPipeline(
            content_fetcher=self.fetcher,
            llm_runner=LLMRunner(self.ctx, self.config.models),
            resolve_bot_name=self.bot_name,
            max_content_length=self.config.search_backend.max_content_length,
        )

    @cached_property
    def translator(self) -> NbnhhshTranslator:
        from ..translators import NbnhhshTranslator

        return NbnhhshTranslator(
            self.config.translation,
            transport=self.transport,
            proxy=self.config.search_backend.proxy or None,
        )

    @cached_property
    def images(self) -> ImageSearchPipeline:
        from ..pipelines.image_search_pipeline import ImageSearchPipeline

        return ImageSearchPipeline(
            engines_cfg=self.config.engines,
            backend_cfg=self.config.search_backend,
            engine_chain=self.chain,
            transport=self.transport,
            fetch_pool=self.fetch_pool,
            workers=self.workers,
        )

    @cached_property
    def reverse(self) -> ReverseImagePipeline:
        from ..pipelines.reverse_image_pipeline import ReverseImagePipeline

        return ReverseImagePipeline(
            reverse_cfg=self.config.reverse_image,
            backend_cfg=self.config.search_backend,
            content_fetcher=self.fetcher if self.config.reverse_image.fetch_content else None,
            google_language=self.config.engines.google_language,
            data_dir=getattr(getattr(self.ctx, "paths", None), "data_dir", None),
            transport=self.transport,
            fetch_pool=self.fetch_pool,
            workers=self.workers,
        )

    def invalidate_summaries(self, *, reset_name: bool) -> None:
        if reset_name:
            self.bot_name.cache.clear()
        for key in ("search", "url"):
            if key in vars(self):
                vars(self)[key].clear_cache()

    def acquire(self) -> None:
        self._active.add(asyncio.current_task())
        self._idle.clear()

    def release(self) -> None:
        self._active.discard(asyncio.current_task())
        if not self._active:
            self._idle.set()

    async def wait_idle(self) -> None:
        await self._idle.wait()

    def stop_requests(self) -> None:
        for task in tuple(self._active):
            task.cancel()
        # 只用于卸载的最后阶段，第三方调用忽略取消时也必须继续回收连接。
        self._idle.set()

    async def aclose(self, keep: PluginRuntime | None = None) -> None:
        """按依赖顺序关闭未复用的资源，不触发未使用的属性。"""

        async def close(name: str) -> None:
            resource = vars(self).get(name)
            if resource is None or name in self._closed_resources or (keep and resource is vars(keep).get(name)):
                return
            try:
                async with asyncio.timeout(10):
                    await resource.aclose()
                self._closed_resources.add(name)
            except Exception as exc:  # noqa: BLE001 - 单个组件清理失败不能阻止其余组件关闭。
                logger.warning("关闭插件资源 %s 失败 (%s)", name, type(exc).__name__)

        async def close_group(*names: str) -> None:
            results = await asyncio.gather(*(close(key) for key in names), return_exceptions=True)
            for name, result in zip(names, results, strict=True):
                if isinstance(result, BaseException):
                    logger.warning("资源 %s 清理被中断 (%s)", name, type(result).__name__)

        try:
            await close_group("reverse", "images", "url", "search", "translator")
            await close_group("fetcher", "bot_name")
            await close_group("fetch_pool", "transport")
        finally:
            if keep is None:
                self.workers.close()


class RetiredRuntimes:
    """按配置切换顺序回收旧实例，避免较新的实例关闭早先请求仍在使用的共享资源。"""

    def __init__(self) -> None:
        self._queue: deque[tuple[PluginRuntime, PluginRuntime | None]] = deque()
        self._task: asyncio.Task[None] | None = None

    def retire(self, old: PluginRuntime, new: PluginRuntime) -> None:
        self._queue.append((old, new))
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        while self._queue:
            old, keep = self._queue[0]
            await old.wait_idle()
            await old.aclose(keep)
            self._queue.popleft()

    async def wait_for_browser(self) -> None:
        # 新旧 Lens 可能共用一个持久化目录，仅识图和登录要等旧浏览器释放。
        while (
            self._task
            and not self._task.done()
            and any(
                "reverse" in vars(old) and keep and vars(old)["reverse"] is not vars(keep).get("reverse")
                for old, keep in self._queue
            )
        ):
            await asyncio.shield(self._task)

    async def join(self) -> None:
        if self._task:
            await asyncio.shield(self._task)

    async def shutdown(self, last: PluginRuntime) -> None:
        self._queue.append((last, None))
        try:
            async with asyncio.timeout(5):
                await asyncio.gather(*(runtime.wait_idle() for runtime, _ in self._queue))
        except TimeoutError:
            for runtime, _ in self._queue:
                runtime.stop_requests()

        # Runner 在 on_unload 前会取消插件的后台任务，队列中的未完成项必须继续清理。
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)
        await self._drain()
        self._task = None
