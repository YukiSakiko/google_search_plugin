"""引擎名称、入口与配置映射。读取配置或打开控制面板时无需导入任何引擎。"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
import logging

from .protocols import DeliveryMode

if TYPE_CHECKING:
    from ..config import EnginesSection, SearchBackendSection
    from ..core.http import HttpTransport
    from ..core.workers import WorkerPool

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EngineConfig(Mapping[str, Any]):
    """运行时只读配置。沿用字典取值接口，单独调用引擎时仍可直接传入字典。"""

    timeout: float
    max_results: int
    proxy: str | None = field(repr=False)
    user_agents: tuple[str, ...]
    api_keys: tuple[str, ...] = field(repr=False)
    options: Mapping[str, Any] = field(repr=False)
    _transport: HttpTransport | None = field(repr=False)
    _workers: WorkerPool | None = field(repr=False)
    _raise_api_errors: bool

    def __getitem__(self, key: str) -> Any:
        if key in self.options:
            return self.options[key]
        if key in self.__slots__ and key != "options":
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        yield from (name for name in self.__slots__ if name != "options")
        yield from self.options

    def __len__(self) -> int:
        return len(self.__slots__) - 1 + len(self.options)


EngineInput = EngineConfig | dict[str, Any]


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


@dataclass(frozen=True, slots=True)
class EngineSpec:
    label: str
    module: str
    class_name: str
    requires_key: bool = False
    delivery_mode: DeliveryMode = "summarize"
    supports_topic: bool = False
    allow_parallel: bool = False

    @property
    def direct(self) -> bool:
        return self.delivery_mode == "direct"

    def load(self) -> type:
        return getattr(import_module(f".{self.module}", __package__), self.class_name)

    def create(self, config: EngineInput) -> Any:
        return self.load()(config)


# label 同时是 4.x 拖拽列表保存到 TOML 的值。
ENGINE_SPECS = {
    "deepseek": EngineSpec("DeepSeek", "deepseek", "DeepSeekEngine", requires_key=True, delivery_mode="direct_answer"),
    "tavily": EngineSpec("Tavily", "tavily", "TavilyEngine", requires_key=True, supports_topic=True),
    "webz": EngineSpec("Webz.io", "webz", "WebzEngine", requires_key=True, delivery_mode="direct"),
    "anysearch": EngineSpec("AnySearch", "anysearch", "AnySearchEngine", delivery_mode="direct"),
    "exa": EngineSpec("Exa", "exa", "ExaEngine", requires_key=True, delivery_mode="direct"),
    "keenable": EngineSpec("Keenable", "keenable", "KeenableEngine", delivery_mode="direct"),
    "you": EngineSpec("You 搜索", "you", "YouSearchEngine", requires_key=True),
    "you_news": EngineSpec("You 新闻", "you", "YouLiveNewsEngine", requires_key=True),
    "google": EngineSpec("Google", "google", "GoogleEngine", allow_parallel=True),
    "bing": EngineSpec("Bing", "bing", "BingEngine", allow_parallel=True),
    "duckduckgo": EngineSpec("DuckDuckGo", "duckduckgo", "DuckDuckGoEngine", allow_parallel=True),
    "sogou": EngineSpec("搜狗", "sogou", "SogouEngine", allow_parallel=True),
    "you_contents": EngineSpec("You 正文", "you", "YouContentsClient", requires_key=True),
    "you_images": EngineSpec("You 图片", "you", "YouImagesEngine", requires_key=True),
}


class EngineRegistry:
    """每份插件配置共享一组延迟构造的网页、图片和正文客户端。"""

    def __init__(
        self,
        engines: EnginesSection,
        backend: SearchBackendSection,
        *,
        llm_timeout_seconds: int = 45,
        transport: HttpTransport | None = None,
        workers: WorkerPool | None = None,
    ) -> None:
        self._engines_cfg = engines
        self._backend_cfg = backend
        self._deepseek_timeout = max(45, llm_timeout_seconds)
        self._transport = transport
        self._workers = workers
        self._user_agents = tuple(backend.user_agents)
        self._active_engines = tuple(name for name in backend.engine_ids if getattr(engines, f"{name}_enabled"))
        self._instances: dict[str, Any] = {}
        self._unavailable: set[str] = set()
        self._keys: dict[str, tuple[str, ...]] = {}

    def config_for(self, name: str) -> EngineConfig:
        if name not in ENGINE_SPECS:
            raise ValueError(f"未知搜索引擎 {name}")
        engines = self._engines_cfg
        backend = self._backend_cfg
        prefix = name + "_"
        options = {}
        for field_name in type(engines).model_fields:
            if not field_name.startswith(prefix):
                continue
            option = field_name[len(prefix) :]
            if option in {"api_keys", "enabled"} or field_name == "you_contents_force":
                continue
            if name == "you" and option.startswith(("news_", "contents_", "images_")):
                continue
            value = engines.anysearch_params_dict if field_name == "anysearch_params" else getattr(engines, field_name)
            options[option] = _freeze(value)

        # You 四个客户端引用同一份密钥，选项与超时仍按各自能力设置。
        group = ENGINE_SPECS[name].module
        key_field = f"{group}_api_keys"
        if key_field in type(engines).model_fields and group not in self._keys:
            self._keys[group] = tuple(getattr(engines, key_field))
        timeout = backend.timeout
        if name == "you_contents":
            timeout = backend.content_timeout
        elif name == "deepseek":
            timeout = self._deepseek_timeout
        return EngineConfig(
            timeout=timeout,
            max_results=backend.max_results,
            proxy=backend.proxy or None,
            user_agents=self._user_agents,
            api_keys=self._keys.get(group, ()),
            options=MappingProxyType(options),
            _transport=self._transport,
            _workers=self._workers,
            _raise_api_errors=name in self._active_engines,
        )

    def get_engine(self, name: str) -> Any:
        if name not in self._instances:
            self._instances[name] = ENGINE_SPECS[name].create(self.config_for(name))
        return self._instances[name]

    def get_optional_engine(self, name: str) -> Any | None:
        """首次构造失败只影响本配置快照中的该服务，直接 get_engine 仍会抛错。"""
        if name in self._unavailable:
            return None
        if name not in ENGINE_SPECS:
            raise KeyError(name)
        try:
            return self.get_engine(name)
        except Exception as exc:  # noqa: BLE001 - 第三方引擎导入或构造失败，不能记录包含凭据的异常文本。
            self._unavailable.add(name)
            logger.warning("%s 初始化失败，已跳过该服务 (%s)", name, type(exc).__name__)
            return None
