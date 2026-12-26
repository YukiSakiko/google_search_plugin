"""受信服务的 HTTP 会话。用户给出的网页和图片链接必须通过 public_fetch。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import aiohttp

from .compression import ResponseTooLarge, iter_decoded


class HttpTransport:
    """跟随插件实例的生命周期，在第一个实际请求所在的事件循环创建连接池。"""

    def __init__(self, *, trace_configs: list[aiohttp.TraceConfig] | None = None) -> None:
        self._session: aiohttp.ClientSession | None = None
        self._closed = False
        self._traces = list(trace_configs or ())

    def add_trace(self, trace: aiohttp.TraceConfig) -> None:
        """独立诊断时在首次发出请求前挂载跟踪器。"""
        if self._closed or self._session is not None:
            raise RuntimeError("请在首次请求前注册 HTTP 跟踪器")
        self._traces.append(trace)

    def session(self) -> aiohttp.ClientSession:
        if self._closed:
            raise RuntimeError("HTTP 连接池已关闭")
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(
                    limit=64,
                    limit_per_host=12,
                    ttl_dns_cache=300,
                    keepalive_timeout=60,
                    happy_eyeballs_delay=0.25,
                ),
                timeout=aiohttp.ClientTimeout(total=20, sock_connect=5),
                trust_env=False,
                cookie_jar=aiohttp.DummyCookieJar(),
                trace_configs=self._traces,
                headers={"Accept-Encoding": "gzip, deflate, br"},
                auto_decompress=False,
            )
        return self._session

    async def aclose(self) -> None:
        self._closed = True
        if self._session is not None:
            await self._session.close()
            self._session = None


@asynccontextmanager
async def session_scope(transport: HttpTransport | None = None) -> AsyncIterator[aiohttp.ClientSession]:
    """插件使用共享池。独立脚本单独创建、释放短期会话。"""
    if transport is not None:
        yield transport.session()
        return
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=20, sock_connect=5),
        trust_env=False,
        cookie_jar=aiohttp.DummyCookieJar(),
        headers={"Accept-Encoding": "gzip, deflate, br"},
        auto_decompress=False,
    ) as session:
        yield session


async def read_limited(response: aiohttp.ClientResponse, max_bytes: int = 2 * 1024 * 1024) -> bytes:
    """响应不得超过字节预算，缺少或伪造长度的分块响应也执行同一限制。"""
    if response.content_length is not None and response.content_length > max_bytes:
        raise ResponseTooLarge("下载内容过大")
    stream = response.content.iter_chunked(65536)
    encoding = response.headers.get("Content-Encoding")
    chunks = [block async for block in iter_decoded(stream, encoding, max_bytes)]
    return b"".join(chunks)
