"""按配置顺序尝试引擎，每次调用独立返回命中引擎与结果。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, NamedTuple

from ..search_engines.protocols import DeliveryMode, SearchRequest
from ..search_engines.registry import ENGINE_SPECS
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
_HEDGE_DELAY = 2.0


def search_time_budget(engines: EnginesSection, backend: SearchBackendSection, llm_timeout_seconds: int = 45) -> int:
    """普通引擎仍共用原有总时限，只有配置可用的 DeepSeek 才预留单独的模型调用时间。"""
    budget = min(2 * backend.timeout, 45)
    if engines.deepseek_enabled and engines.deepseek_api_keys and "deepseek" in backend.engine_ids:
        budget += max(45, llm_timeout_seconds)
    return budget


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
    def delivery_mode(self) -> DeliveryMode:
        """保留原有 (results, engine) 解包方式，按本次命中的引擎选择交付方式。"""
        return ENGINE_SPECS[self.engine].delivery_mode if self.engine else "summarize"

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
        llm_timeout_seconds: int = 45,
        transport: HttpTransport | None = None,
        workers: WorkerPool | None = None,
    ) -> None:
        self._engines_cfg = engines
        self._backend_cfg = backend
        self._deepseek_timeout = max(45, llm_timeout_seconds)
        self._common = _build_common_cfg(backend)
        if transport is not None:
            self._common["_transport"] = transport
        if workers is not None:
            self._common["_workers"] = workers
        self._active_engines = tuple(name for name in backend.engine_ids if getattr(engines, f"{name}_enabled"))
        self._circuits = {name: _Circuit() for name in self._active_engines}
        self._instances: dict[str, Any] = {}
        self._unavailable: set[str] = set()

    def get_engine(self, name: str) -> Any:
        if name not in self._instances:
            spec = ENGINE_SPECS[name]
            config = _build_engine_dict(name, self._engines_cfg, self._common)
            if name in self._circuits:
                config["_raise_api_errors"] = True
            if name == "you_contents":
                config["timeout"] = self._backend_cfg.content_timeout
            elif name == "deepseek":
                config["timeout"] = self._deepseek_timeout
            self._instances[name] = spec.create(config)
        return self._instances[name]

    def get_optional_engine(self, name: str) -> Any | None:
        """可选能力首次使用时构造。失败只影响本配置快照中的该服务，直接 get_engine 仍会抛错。"""
        if name in self._unavailable:
            return None
        try:
            return self.get_engine(name)
        except Exception as exc:  # noqa: BLE001 - 第三方引擎导入或构造失败，不能记录包含凭据的异常文本。
            if name not in ENGINE_SPECS:
                raise
            self._unavailable.add(name)
            logger.warning("%s 初始化失败，已跳过该服务 (%s)", name, type(exc).__name__)
            return None

    def __getattr__(self, name: str) -> Any:
        """兼容原有的 chain.bing、chain.you_contents 等访问方式。"""
        if name in ENGINE_SPECS:
            return self.get_engine(name)
        raise AttributeError(name)

    async def _attempt(self, name: str, request: SearchRequest, deadline: float | None) -> SearchResponse | None:
        now = asyncio.get_running_loop().time()
        if deadline is not None and now >= deadline:
            return None
        circuit = self._circuits[name]
        generation = circuit.acquire()
        if generation is None:
            return None
        until = now + self._deepseek_timeout if deadline is None else min(now + self._backend_cfg.timeout, deadline)
        budget = asyncio.timeout_at(until)
        failed = None
        try:
            spec = ENGINE_SPECS[name]
            engine = self.get_optional_engine(name)
            if engine is None or (spec.requires_key and not engine.has_api_keys()):
                return None
            async with budget:
                results = await request.execute(engine, supports_topic=spec.supports_topic)
            failed = False
            if results:
                logger.info("%s 搜索成功，返回 %d 条", name, len(results))
                return SearchResponse(results, name)
        except Exception as exc:  # noqa: BLE001 - 第三方引擎异常文本可能包含代理或凭据。
            if budget.expired() and until == deadline:
                # 已被上游引擎用掉一部分时间，不能把整条链的超时算作当前服务故障。
                logger.warning("搜索链已达到总时限")
            else:
                failed = True
                logger.warning("%s 搜索失败 (%s)", name, type(exc).__name__)
        finally:
            circuit.finish(generation, failed=failed)
        return None

    async def _try_pair(
        self, primary: str, secondary: str, request: SearchRequest, deadline: float
    ) -> tuple[SearchResponse | None, int]:
        """只在主引擎仍挂起时启动相邻的免费备选，返回实际尝试的引擎数。"""
        async with asyncio.TaskGroup() as tasks:
            first = tasks.create_task(self._attempt(primary, request, deadline))
            await asyncio.wait((first,), timeout=_HEDGE_DELAY)
            if first.done():
                return first.result(), 1
            second = tasks.create_task(self._attempt(secondary, request, deadline))
            done, _ = await asyncio.wait((first, second), return_when=asyncio.FIRST_COMPLETED)
            # 同一轮都完成时沿用用户顺序。空结果或失败不得取消仍在运行的引擎。
            winner, other = (first, second) if first in done else (second, first)
            result = winner.result()
            if result is None:
                return await other, 2
            other.cancel()
            return result, 2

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
        request = SearchRequest(query, num_results, tavily_topic)
        loop = asyncio.get_running_loop()
        timeout = self._backend_cfg.timeout
        deadline = loop.time() + min(2 * timeout, 45)
        order = self._active_engines
        index = 0
        while index < len(order):
            name = order[index]
            consumed = 1
            if name == "deepseek":
                started = loop.time()
                result = await self._attempt(name, request, None)
                deadline += loop.time() - started
            elif (
                self._backend_cfg.parallel_fallback
                and index + 1 < len(order)
                and ENGINE_SPECS[name].allow_parallel
                and ENGINE_SPECS[order[index + 1]].allow_parallel
                and loop.time() + _HEDGE_DELAY < deadline
            ):
                result, consumed = await self._try_pair(name, order[index + 1], request, deadline)
            else:
                result = await self._attempt(name, request, deadline)
            if result is not None:
                return result
            index += consumed
        return SearchResponse([], "")
