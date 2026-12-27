"""阻塞的解析和同步网络库使用插件自己的有界线程池。"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, TypeVar
import asyncio

_T = TypeVar("_T")


class WorkerPool:
    def __init__(self, max_workers: int = 4, *, thread_name_prefix: str = "gsp-worker") -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_name_prefix)
        self._slots = asyncio.Semaphore(max_workers)
        self._closed = False

    async def run(self, fn: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
        if self._closed:
            raise RuntimeError("插件线程池已关闭")
        await self._slots.acquire()
        try:
            future = asyncio.get_running_loop().run_in_executor(self._executor, partial(fn, *args, **kwargs))
        except RuntimeError:
            self._slots.release()
            raise
        # 调用者取消时同步函数仍会运行。只在工作真正结束后腾出配额，避免反复超时挤爆提交队列。
        future.add_done_callback(self._done)
        return await asyncio.shield(future)

    def _done(self, future: asyncio.Future[Any]) -> None:
        self._slots.release()
        if not future.cancelled():
            future.exception()

    def close(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)


async def run_worker(fn: Callable[..., _T], /, *args: Any, workers: WorkerPool | None = None, **kwargs: Any) -> _T:
    """正常使用插件运行时的共享池，独立调用时用完即关。"""
    if workers is not None:
        return await workers.run(fn, *args, **kwargs)
    pool = WorkerPool(1)
    try:
        return await pool.run(fn, *args, **kwargs)
    finally:
        pool.close()
