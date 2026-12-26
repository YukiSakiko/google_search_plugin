"""MaiBot 搜索插件入口。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from copy import deepcopy
from functools import lru_cache
from typing import Any

from maibot_sdk import Command, MaiBotPlugin

from .config import GoogleSearchPluginConfig, LEGACY_ENGINE_ORDER
from .config_migration import build_legacy_upgrade_template, migrate_raw_config
from .config_ui import build_config_ui_schema
from .core.runtime import PluginRuntime, RetiredRuntimes
from .lens_widgets import LensWidgets
from .tool_handlers import SearchTools

logger = logging.getLogger(__name__)


def _component_states(cfg: GoogleSearchPluginConfig) -> dict[str, tuple[str, bool]]:
    return {
        "abbreviation_translate": ("tool", cfg.translation.enabled),
        "image_search": ("tool", cfg.actions.image_search_enabled),
        "reverse_image_search": ("tool", cfg.reverse_image.enabled),
    }


class GoogleSearchPlugin(SearchTools, LensWidgets, MaiBotPlugin):
    config_model = GoogleSearchPluginConfig
    config_reload_subscriptions = ("bot", "model")

    def __init__(self) -> None:
        super().__init__()
        self._lifecycle_lock = asyncio.Lock()
        self._runtime: PluginRuntime | None = None
        self._retired = RetiredRuntimes()
        self._registered: dict[str, tuple[str, bool]] = {}

    @classmethod
    def build_config_schema(cls, **plugin_info: str) -> dict[str, Any]:
        return deepcopy(cls._config_schema(tuple(sorted(plugin_info.items()))))

    @classmethod
    @lru_cache(maxsize=8)
    def _config_schema(cls, info: tuple[tuple[str, str], ...]) -> dict[str, Any]:
        return build_config_ui_schema(super().build_config_schema(**dict(info)))

    def get_default_config(self) -> dict[str, Any]:
        return build_legacy_upgrade_template(super().get_default_config())

    def normalize_plugin_config(self, config_data: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
        raw, migrated = migrate_raw_config(config_data)
        normalized, changed = super().normalize_plugin_config(raw)
        return normalized, changed or migrated

    @asynccontextmanager
    async def _use_runtime(self, *, browser: bool = False) -> AsyncIterator[PluginRuntime]:
        if browser:
            await self._retired.wait_for_browser()
        # 同一事件循环内，读取快照并登记使用者之间不让出执行权。
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("插件未加载")
        runtime.acquire()
        try:
            yield runtime
        finally:
            runtime.release()

    def _build_runtime(self, previous: PluginRuntime | None = None) -> PluginRuntime:
        return PluginRuntime(self.ctx, self.config, previous)

    async def on_load(self) -> None:
        async with self._lifecycle_lock:
            if self._runtime is None:
                self._runtime = self._build_runtime()
                self._registered = _component_states(self._runtime.config)
                logger.info("google_search_plugin v%s 已加载", self.config.plugin.version)

    async def on_unload(self) -> None:
        async with self._lifecycle_lock:
            runtime, self._runtime = self._runtime, None
            self._registered.clear()
            if runtime:
                cleanup = asyncio.create_task(self._retired.shutdown(runtime))
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise

    async def on_config_update(self, scope: str, config_data: dict[str, Any], version: str) -> None:
        # Runner 在回调前已将新配置注入 self.config。
        async with self._lifecycle_lock:
            old = self._runtime
            if old is None:
                return
            # 当前 Runner 使用 self / bot / model，兼容旧调用方的 plugin / global。
            if scope not in {"self", "plugin"}:
                if scope in {"bot", "global", "model"}:
                    old.invalidate_summaries(reset_name=scope != "model")
                return
            if self.config != old.config:
                try:
                    new = self._build_runtime(old)
                except Exception as exc:
                    logger.error("配置更新失败，继续使用上一版配置 (%s)", type(exc).__name__)
                    raise RuntimeError("搜索插件配置更新失败") from None
                self._runtime = new
                self._retired.retire(old, new)
            await self._sync_component_states()

    def _effective_config(self) -> GoogleSearchPluginConfig:
        if self._runtime is not None:
            return self._runtime.config
        try:
            return self.config
        except RuntimeError:
            return GoogleSearchPluginConfig()

    def _configured_component_states(self) -> dict[str, tuple[str, bool]]:
        return _component_states(self._effective_config())

    def _web_search_rpc_timeout_ms(self) -> int:
        cfg = self._effective_config()
        backend = cfg.search_backend
        search = min(backend.timeout * 2, 45)
        return (cfg.models.llm_timeout_seconds + search + backend.content_timeout + 15) * 1000

    def _reverse_image_rpc_timeout_ms(self) -> int:
        from .pipelines.reverse_image_pipeline import reverse_rpc_budget

        cfg = self._effective_config()
        return reverse_rpc_budget(cfg.reverse_image, cfg.search_backend) * 1000

    def get_components(self) -> list[dict[str, Any]]:
        """禁用的工具也要注册，便于宿主热启用。RPC 超时由声明顶层 metadata 指定。"""
        components = super().get_components()
        states = self._configured_component_states()
        timeouts = {
            "web_search": self._web_search_rpc_timeout_ms(),
            "image_search": 30_000,
            "reverse_image_search": self._reverse_image_rpc_timeout_ms(),
            "abbreviation_translate": (self._effective_config().translation.timeout_seconds + 5) * 1000,
        }
        for component in components:
            name = component["name"]
            metadata = component["metadata"]
            if name in timeouts:
                metadata["timeout_ms"] = timeouts[name]
            if name in states:
                metadata["enabled"] = states[name][1]
        return components

    async def _sync_component_states(self) -> None:
        for name, state in self._configured_component_states().items():
            if self._registered.get(name) == state:
                continue
            kind, enabled = state
            try:
                component = self.ctx.component
                toggle = component.enable_component if enabled else component.disable_component
                async with asyncio.timeout(2):
                    result = await toggle(name, kind)
            except Exception as exc:
                logger.warning("切换 %s 启用状态失败 (%s)", name, type(exc).__name__)
                continue
            if result is False or (isinstance(result, dict) and not result.get("success")):
                logger.warning("宿主拒绝切换 %s 启用状态", name)
                continue
            self._registered[name] = state

    @Command("google_search_status", description="查询联网搜索插件状态", pattern=r"^/google_search_status\s*$")
    async def handle_status(self, stream_id: str = "", **kwargs: Any) -> tuple[bool, str, bool]:
        cfg = self._effective_config()
        engines = [name for name in LEGACY_ENGINE_ORDER if getattr(cfg.engines, f"{name}_enabled")]
        reverse = cfg.reverse_image
        names = [name for name in ("google_lens", "yandex", "bing") if getattr(reverse, f"{name}_enabled")]
        reverse_status = f"已启用 ({', '.join(names) or '无可用子引擎'})" if reverse.enabled else "未启用"
        message = "\n".join(
            [
                f"google_search_plugin v{cfg.plugin.version}",
                f"模型 task: {cfg.models.model_name}  温度: {cfg.models.temperature}",
                f"搜索顺序: {' → '.join(cfg.search_backend.engine_ids) or '(空，不发起网页搜索)'}",
                f"启用引擎: {', '.join(engines) or '(无)'}",
                f"图片搜索: {'已启用' if cfg.actions.image_search_enabled else '未启用'}",
                f"以图搜图: {reverse_status}",
                f"缩写翻译: {'已启用' if cfg.translation.enabled else '未启用'}",
                f"组件就绪: {'是' if self._runtime else '否'}",
            ]
        )
        if stream_id:
            await self.ctx.send.text(message, stream_id)
        return True, message, True


def create_plugin() -> GoogleSearchPlugin:
    return GoogleSearchPlugin()
