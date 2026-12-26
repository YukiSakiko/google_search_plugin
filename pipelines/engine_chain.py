"""按配置顺序尝试引擎，每次调用独立返回命中引擎与结果。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, NamedTuple

from ..search_engines.registry import (
    ENGINE_SPECS,
)
from ..search_engines.registry import (
    build_common_cfg as _build_common_cfg,
)
from ..search_engines.registry import (
    build_engine_dict as _build_engine_dict,
)

if TYPE_CHECKING:
    from ..config import EnginesSection, SearchBackendSection
    from ..core.http import HttpTransport
    from ..core.workers import WorkerPool
    from ..search_engines.base import SearchResult

logger = logging.getLogger(__name__)
_BACKOFF_SECONDS = (60, 120, 300)


@dataclass(slots=True)
class _Circuit:
    failures: int = 0
    retry_at: float = 0
    probing: bool = False
    generation: int = 0

    def acquire(self) -> int | None:
        if self.probing or self.retry_at > monotonic():
            return None
        self.probing = bool(self.retry_at)
        return self.generation

    def finish(self, generation: int, *, failed: bool | None) -> None:
        # 已熔断时，之前并发发出的请求不能提前结束冷却或连续增加退避。
        if generation != self.generation:
            return
        self.probing = False
        if failed is None:
            return
        if not failed:
            self.failures = 0
            self.retry_at = 0
            return
        self.failures = min(self.failures + 1, len(_BACKOFF_SECONDS) + 1)
        if self.failures >= 2:
            self.retry_at = monotonic() + _BACKOFF_SECONDS[self.failures - 2]
            self.generation += 1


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
        self._circuits = {name: _Circuit() for name in backend.engine_ids if getattr(engines, f"{name}_enabled")}
        self._instances: dict[str, Any] = {}

    def get_engine(self, name: str) -> Any:
        if name not in self._instances:
            spec = ENGINE_SPECS[name]
            config = _build_engine_dict(name, self._engines_cfg, self._common)
            if name in self._circuits:
                config["_raise_api_errors"] = True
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
        loop = asyncio.get_running_loop()
        timeout = self._backend_cfg.timeout
        deadline = loop.time() + min(2 * timeout, 45)
        for name, circuit in self._circuits.items():
            now = loop.time()
            if now >= deadline:
                break
            generation = circuit.acquire()
            if generation is None:
                continue
            failed = None
            until = min(now + timeout, deadline)
            budget = asyncio.timeout_at(until)
            try:
                engine = self.get_engine(name)
                if ENGINE_SPECS[name].requires_key and not engine.has_api_keys():
                    continue
                async with budget:
                    if name == "tavily":
                        results = await engine.search(query, num_results, topic=tavily_topic)
                    else:
                        results = await engine.search(query, num_results)
                failed = False
                if results:
                    logger.info("%s 搜索成功，返回 %d 条", name, len(results))
                    return SearchResponse(results, name)
            except Exception as exc:  # noqa: BLE001
                if budget.expired() and until == deadline:
                    # 已被上游引擎用掉一部分时间，不能把整条链的超时算作当前服务故障。
                    logger.warning("搜索链已达到总时限")
                    break
                failed = True
                # 第三方引擎可能在构造或请求期间失败，异常文本可能包含代理或凭据。
                logger.warning("%s 搜索失败: %s", name, type(exc).__name__)
            finally:
                circuit.finish(generation, failed=failed)
        return SearchResponse([], "")
