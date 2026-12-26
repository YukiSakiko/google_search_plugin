"""同一事件循环内有界的 LRU、过期时间与请求合并。"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Hashable
from dataclasses import dataclass
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass(slots=True)
class _Flight(Generic[V]):
    task: asyncio.Task[V]
    users: int = 0


class AsyncTTLCache(Generic[K, V]):
    """每个键只运行一个 loader。最后一位等待者退出时取消未完成的工作。"""

    def __init__(
        self,
        maxsize: int = 128,
        ttl: float = 60,
        *,
        max_inflight: int = 16,
        max_weight: int | None = None,
        weigh: Callable[[V], int] | None = None,
    ) -> None:
        if max_inflight < 1:
            raise ValueError("max_inflight 必须为正数")
        self._maxsize = maxsize
        self._ttl = ttl
        self._max_weight = max_weight
        self._weigh = weigh
        self._weight = 0
        self._data: OrderedDict[K, tuple[V, float, int]] = OrderedDict()
        self._epoch = 0
        self._inflight: dict[tuple[int, K], _Flight[V]] = {}
        self._limit = max_inflight
        self._space = asyncio.Event()
        self._closed = False

    def __len__(self) -> int:
        return len(self._data)

    def pop(self, key: K) -> V | None:
        entry = self._data.pop(key, None)
        if entry is None:
            return None
        self._weight -= entry[2]
        return entry[0]

    def get(self, key: K) -> V | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        value, expires, _ = entry
        if expires <= time.monotonic():
            self.pop(key)
            return None
        self._data.move_to_end(key)
        return value

    def put(self, key: K, value: V, *, ttl: float | None = None) -> None:
        duration = self._ttl if ttl is None else ttl
        self.pop(key)
        if self._closed or self._maxsize <= 0 or duration <= 0 or value is None:
            return
        weight = max(0, self._weigh(value)) if self._weigh else 1
        if self._max_weight is not None and weight > self._max_weight:
            return
        now = time.monotonic()
        if len(self._data) >= self._maxsize or (
            self._max_weight is not None and self._weight + weight > self._max_weight
        ):
            # 各条目的有效期不同，过期项也可能刚被访问过。
            for old_key in [k for k, (_, expires, _) in self._data.items() if expires <= now]:
                self.pop(old_key)
        self._data[key] = (value, now + duration, weight)
        self._weight += weight
        while len(self._data) > self._maxsize or (self._max_weight is not None and self._weight > self._max_weight):
            self._weight -= self._data.popitem(last=False)[1][2]

    async def get_or_create(
        self,
        key: K,
        factory: Callable[[], Awaitable[V]],
        *,
        cache_if: Callable[[V], bool] = bool,
        ttl: float | Callable[[V], float] | None = None,
    ) -> V:
        while True:
            if self._closed:
                raise RuntimeError("缓存已关闭")
            value = self.get(key)
            if value is not None:
                return value
            ticket = self._epoch, key
            flight = self._inflight.get(ticket)
            if flight is not None:
                break
            if len(self._inflight) < self._limit:

                async def load() -> V:
                    result = await factory()
                    # loader 可能在清理时吞掉取消信号，旧请求此时已让位给同键的新请求。
                    owner = self._inflight.get(ticket)
                    if (
                        ticket[0] == self._epoch
                        and owner is not None
                        and owner.task is asyncio.current_task()
                        and cache_if(result)
                    ):
                        self.put(key, result, ttl=ttl(result) if callable(ttl) else ttl)
                    return result

                flight = _Flight(asyncio.create_task(load()))
                self._inflight[ticket] = flight
                break
            self._space.clear()
            await self._space.wait()

        flight.users += 1
        try:
            return await asyncio.shield(flight.task)
        finally:
            flight.users -= 1
            if not flight.users:
                if self._inflight.get(ticket) is flight:
                    del self._inflight[ticket]
                    self._space.set()
                if not flight.task.done():
                    flight.task.cancel()
                    await asyncio.gather(flight.task, return_exceptions=True)
                elif not flight.task.cancelled():
                    flight.task.exception()

    def clear(self) -> None:
        """使已有值失效。在途请求仍可回复原调用方，但不能填回过期结果。"""
        self._epoch += 1
        self._data.clear()
        self._weight = 0

    async def aclose(self) -> None:
        self._closed = True
        self.clear()
        tasks = [f.task for f in self._inflight.values()]
        self._inflight.clear()
        self._space.set()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
