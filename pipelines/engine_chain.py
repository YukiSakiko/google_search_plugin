"""按配置顺序尝试引擎，每次调用独立返回命中引擎与结果。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NamedTuple

from ..search_engines.registry import (
    ENGINE_SPECS,
    build_common_cfg as _build_common_cfg,
    build_engine_dict as _build_engine_dict,
)

if TYPE_CHECKING:
    from ..config import EnginesSection, SearchBackendSection
    from ..core.http import HttpTransport
    from ..core.workers import WorkerPool
    from ..search_engines.base import SearchResult

logger = logging.getLogger(__name__)


class SearchResponse(NamedTuple):
    results: list[SearchResult]
    engine: str

    @property
    def inline_answer(self) -> str | None:
        """Tavily 和 DeepSeek 将本次生成的摘要放在来源列表之前。"""
        if self.results and self.results[0].rank == -1:
            return self.results[0].content or None
        return None


class EngineChain:
    """同一套配置内按需构建并复用网页、图片和正文引擎。"""

    def __init__(
        self,
        engines: EnginesSection,
        backend: SearchBackendSection,
        *,
        transport: HttpTransport | None = None,
        workers: WorkerPool | None = None,
    ) -> None:
        self._engines_cfg = engines
        self._backend_cfg = backend
        self._common = _build_common_cfg(backend)
        if transport is not None:
            self._common["_transport"] = transport
        if workers is not None:
            self._common["_workers"] = workers
        self._order = tuple(name for name in backend.engine_ids if getattr(engines, f"{name}_enabled"))
        self._instances: dict[str, Any] = {}

    def get_engine(self, name: str) -> Any:
        if name not in self._instances:
            spec = ENGINE_SPECS[name]
            config = _build_engine_dict(name, self._engines_cfg, self._common)
            if name == "you_contents":
                config["timeout"] = self._backend_cfg.content_timeout
            self._instances[name] = spec.create(config)
        return self._instances[name]

    def __getattr__(self, name: str) -> Any:
        """兼容原有的 chain.bing、chain.you_contents 等访问方式。"""
        if name in ENGINE_SPECS:
            return self.get_engine(name)
        raise AttributeError(name)

    async def search_with_fallback(
        self,
        query: str,
        num_results: int,
        *,
        tavily_topic: str | None = None,
    ) -> SearchResponse:
        query = query.strip()
        if not query:
            return SearchResponse([], "")
        for name in self._order:
            try:
                engine = self.get_engine(name)
                if ENGINE_SPECS[name].requires_key and not engine.has_api_keys():
                    continue
                if name == "tavily":
                    results = await engine.search(query, num_results, topic=tavily_topic)
                else:
                    results = await engine.search(query, num_results)
                if results:
                    logger.info("%s 搜索成功，返回 %d 条", name, len(results))
                    return SearchResponse(results, name)
            except Exception as exc:
                # 第三方引擎可能在构造或请求期间失败，异常文本可能包含代理或凭据。
                logger.warning("%s 搜索失败: %s", name, type(exc).__name__)
        return SearchResponse([], "")
