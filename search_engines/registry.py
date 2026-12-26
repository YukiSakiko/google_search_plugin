"""引擎名称、入口与配置映射。读取配置或打开控制面板时无需导入任何引擎。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import EnginesSection, SearchBackendSection


@dataclass(frozen=True, slots=True)
class EngineSpec:
    label: str
    module: str
    class_name: str
    requires_key: bool = False
    direct: bool = False

    def load(self) -> type:
        return getattr(import_module(f".{self.module}", __package__), self.class_name)

    def create(self, config: dict[str, Any]) -> Any:
        return self.load()(config)


# label 同时是 4.x 拖拽列表保存到 TOML 的值。
ENGINE_SPECS = {
    "deepseek": EngineSpec("DeepSeek", "deepseek", "DeepSeekEngine", requires_key=True),
    "tavily": EngineSpec("Tavily", "tavily", "TavilyEngine", requires_key=True),
    "webz": EngineSpec("Webz.io", "webz", "WebzEngine", requires_key=True, direct=True),
    "anysearch": EngineSpec("AnySearch", "anysearch", "AnySearchEngine", direct=True),
    "exa": EngineSpec("Exa", "exa", "ExaEngine", requires_key=True, direct=True),
    "keenable": EngineSpec("Keenable", "keenable", "KeenableEngine", direct=True),
    "you": EngineSpec("You 搜索", "you", "YouSearchEngine", requires_key=True),
    "you_news": EngineSpec("You 新闻", "you", "YouLiveNewsEngine", requires_key=True),
    "google": EngineSpec("Google", "google", "GoogleEngine"),
    "bing": EngineSpec("Bing", "bing", "BingEngine"),
    "duckduckgo": EngineSpec("DuckDuckGo", "duckduckgo", "DuckDuckGoEngine"),
    "sogou": EngineSpec("搜狗", "sogou", "SogouEngine"),
    "you_contents": EngineSpec("You 正文", "you", "YouContentsClient", requires_key=True),
    "you_images": EngineSpec("You 图片", "you", "YouImagesEngine", requires_key=True),
}


def build_common_cfg(backend: SearchBackendSection) -> dict[str, Any]:
    return {
        "timeout": backend.timeout,
        "proxy": backend.proxy or None,
        "max_results": backend.max_results,
        "user_agents": tuple(backend.user_agents),
    }


def build_engine_dict(
    engine_name: str,
    engines: EnginesSection,
    common: dict[str, Any],
) -> dict[str, Any]:
    """按配置前缀只传当前服务的字段。You 的四个入口共用密钥，其他选项各自独立。"""
    if engine_name not in ENGINE_SPECS:
        raise ValueError(f"未知搜索引擎 {engine_name}")
    cfg = common.copy()
    prefix = engine_name + "_"
    for field in type(engines).model_fields:
        if not field.startswith(prefix):
            continue
        name = field[len(prefix) :]
        if engine_name == "you" and name.startswith(("news_", "contents_", "images_")):
            continue
        value = getattr(engines, field)
        cfg[name] = value.copy() if isinstance(value, list) else value
    if engine_name.startswith("you_"):
        cfg["api_keys"] = engines.you_api_keys.copy()
    elif engine_name == "duckduckgo" and cfg["timelimit"] == "none":
        cfg["timelimit"] = None
    elif engine_name == "anysearch":
        cfg["params"] = json.loads(cfg["params"]) if cfg["params"] else {}
        if cfg["zone"] == "auto":
            cfg["zone"] = ""
    return cfg
