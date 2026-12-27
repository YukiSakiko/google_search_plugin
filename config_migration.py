"""4.x 配置兼容。迁移先于 SDK 合并默认值，显式空顺序和旧密钥均保留用户意图。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, get_args
import logging

from .search_engines.registry import ENGINE_SPECS

logger = logging.getLogger(__name__)
_LEGACY_PROVIDERS = ("tavily", "you", "deepseek")
_LEGACY_ENGINE_ORDER_MARKER = "__legacy_engine_order__"

EngineId = Literal[
    "deepseek",
    "tavily",
    "webz",
    "anysearch",
    "exa",
    "keenable",
    "you",
    "you_news",
    "google",
    "bing",
    "duckduckgo",
    "sogou",
]
LEGACY_ENGINE_ORDER: tuple[EngineId, ...] = get_args(EngineId)
ENGINE_LABELS: dict[EngineId, str] = {name: ENGINE_SPECS[name].label for name in LEGACY_ENGINE_ORDER}


def legacy_engine_order(default_engine: EngineId = "bing") -> list[EngineId]:
    return [default_engine, *(engine for engine in LEGACY_ENGINE_ORDER if engine != default_engine)]


def build_legacy_upgrade_template(defaults: dict[str, Any]) -> dict[str, Any]:
    """早期 Runner 会按默认模板裁剪旧字段，只有实例入口提供这些占位符。"""
    return {
        **defaults,
        "search_backend": {**defaults["search_backend"], "engine_order": [_LEGACY_ENGINE_ORDER_MARKER]},
        "engines": {**defaults["engines"], **{f"{p}_api_key": "" for p in _LEGACY_PROVIDERS}},
    }


def migrate_backend(backend: Mapping[str, Any]) -> Mapping[str, Any]:
    preferred = backend.get("default_engine", "bing")
    if not isinstance(preferred, str) or preferred not in ENGINE_LABELS:
        logger.warning("旧版默认搜索引擎无效，使用 Bing 作为兼容默认值")
        preferred = "bing"
        backend = {**backend, "default_engine": preferred}
    order = backend.get("engine_order")
    if order is None or order == [_LEGACY_ENGINE_ORDER_MARKER]:
        order = legacy_engine_order(preferred)
    if isinstance(order, list) and any(isinstance(row, str) for row in order):
        rows = [{"engine": ENGINE_LABELS.get(row, row)} if isinstance(row, str) else row for row in order]
        return {**backend, "engine_order": rows}
    return backend


def migrate_raw_config(config: Mapping[str, Any] | None) -> tuple[dict[str, Any], bool]:
    raw = dict(config or {})
    changed = False
    backend = raw.get("search_backend")
    if isinstance(backend, Mapping):
        raw["search_backend"] = migrate_backend(backend)
        changed = raw["search_backend"] is not backend

    source = raw.get("engines")
    if not isinstance(source, Mapping):
        return raw, changed
    engines = dict(source)
    if engines.get("anysearch_zone") == "":
        engines["anysearch_zone"] = "auto"
        changed = True
    for provider in _LEGACY_PROVIDERS:
        old_field, list_field = f"{provider}_api_key", f"{provider}_api_keys"
        if old_field not in engines:
            continue
        old_key = engines.pop(old_field)
        changed = True
        if old_key is None:
            continue
        if not isinstance(old_key, str):
            raise ValueError(f"engines.{old_field} 必须是字符串")  # noqa: TRY004 - 兼容配置迁移的值错误契约。
        if not (old_key := old_key.strip()):
            continue
        keys = engines.get(list_field, [])
        if not isinstance(keys, list):
            raise ValueError(f"engines.{list_field} 必须是密钥列表")  # noqa: TRY004 - 同上。
        if not any(isinstance(key, str) and key.strip() == old_key for key in keys):
            engines[list_field] = [*keys, old_key]
    raw["engines"] = engines
    return raw, changed
