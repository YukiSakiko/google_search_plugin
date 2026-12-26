"""神奇海螺缩写查询。区分有效空结果和临时故障。"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import aiohttp

from ..core.cache import AsyncTTLCache
from ..core.http import HttpTransport, read_limited, session_scope


class TranslatorAPIError(RuntimeError):
    """翻译服务故障，不应写入未查到释义的缓存。"""


@dataclass(slots=True)
class TranslationResult:
    query: str
    translations: list[str]
    source: str = "nbnhhsh"
    cached: bool = False


def _translations(payload: bytes) -> tuple[str, ...]:
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        raise TranslatorAPIError("翻译服务返回了无效的数据") from None
    if data == []:
        return ()
    if not isinstance(data, list) or not isinstance(data[0], dict):
        raise TranslatorAPIError("翻译服务返回了未知格式")
    items = data[0].get("trans")
    if items is None and ("name" in data[0] or "trans" in data[0]):
        return ()
    if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
        raise TranslatorAPIError("翻译结果格式无效")
    return tuple(dict.fromkeys(item.strip() for item in items if item.strip()))[:20]


class NbnhhshTranslator:
    name = "nbnhhsh"

    def __init__(self, config: dict[str, Any] | None = None, *, transport: HttpTransport | None = None) -> None:
        config = config or {}
        self.api_url = config.get("api_url", "https://lab.magiconch.com/api/nbnhhsh/guess")
        self.timeout = max(1, min(60, config.get("timeout", 10)))
        self.max_retries = max(1, min(5, config.get("max_retries", 3)))
        self._proxy = config.get("proxy") or None
        self._transport = transport
        self._ttl = config.get("cache_ttl", 3600)
        self._cache = AsyncTTLCache[str, tuple[str, ...]](
            maxsize=config.get("cache_size", 1000),
            ttl=self._ttl,
            max_weight=1_000_000,
            weigh=lambda items: sum(map(len, items)),
        )

    async def translate(self, query: str) -> TranslationResult:
        query = query.strip()
        if not query:
            return TranslationResult(query, [])
        if len(query) > 64:
            raise ValueError("缩写不能超过 64 个字符")
        key = query.lower()
        cached = self._cache.get(key)
        if cached is not None:
            return TranslationResult(query, list(cached), cached=True)
        values = await self._cache.get_or_create(
            key,
            lambda: self._call_api(key),
            cache_if=lambda _: True,
            ttl=lambda items: self._ttl if items else min(120, self._ttl),
        )
        return TranslationResult(query, list(values))

    async def _call_api(self, query: str) -> tuple[str, ...]:
        try:
            async with asyncio.timeout(self.timeout), session_scope(self._transport) as session:
                for attempt in range(self.max_retries):
                    delay = 0.25 * 2**attempt
                    try:
                        async with session.post(
                            self.api_url,
                            json={"text": query},
                            proxy=self._proxy,
                            allow_redirects=False,
                            timeout=aiohttp.ClientTimeout(total=self.timeout, sock_connect=min(5, self.timeout)),
                        ) as response:
                            if response.status == 200:
                                return _translations(await read_limited(response, 128 * 1024))
                            if response.status != 429 and response.status < 500:
                                raise TranslatorAPIError(f"翻译服务拒绝请求 (HTTP {response.status})")
                            retry_after = response.headers.get("Retry-After", "")
                            if retry_after.isdecimal():
                                delay = max(delay, int(retry_after))
                    except (aiohttp.ClientConnectionError, TimeoutError, aiohttp.ClientPayloadError):
                        pass
                    if attempt + 1 >= self.max_retries or delay >= self.timeout:
                        break
                    await asyncio.sleep(delay)
        except (TimeoutError, aiohttp.ClientError, ValueError):
            raise TranslatorAPIError("翻译服务请求失败") from None
        raise TranslatorAPIError("翻译服务暂时不可用")

    async def aclose(self) -> None:
        await self._cache.aclose()
