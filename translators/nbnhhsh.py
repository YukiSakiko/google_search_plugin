"""神奇海螺缩写查询。区分有效空结果和临时故障。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import asyncio
import json

import aiohttp

from ..core.cache import AsyncTTLCache
from ..core.http import HttpTransport, read_limited, session_scope

if TYPE_CHECKING:
    from ..config import TranslationSection

_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


class TranslatorAPIError(RuntimeError):
    """翻译服务故障，不应写入未查到释义的缓存。"""


@dataclass(frozen=True, slots=True)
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
    row = data[0]
    if row.get("error") or row.get("success", True) is not True:
        raise TranslatorAPIError("翻译服务返回了错误")
    name = row.get("name")
    if "name" in row and (not isinstance(name, str) or not name.strip()):
        raise TranslatorAPIError("翻译结果名称无效")
    items = row.get("trans")
    if items is None and name:
        return ()
    if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
        raise TranslatorAPIError("翻译结果格式无效")
    return tuple(dict.fromkeys(item.strip() for item in items if item.strip()))[:20]


def _result_chars(items: tuple[str, ...]) -> int:
    if len(items) == 1:
        return len(items[0])
    return sum(map(len, items))


class NbnhhshTranslator:
    name = "nbnhhsh"

    def __init__(
        self,
        config: TranslationSection | dict[str, Any] | None = None,
        *,
        transport: HttpTransport | None = None,
        proxy: str | None = None,
    ) -> None:
        # 宿主直接传配置节，独立调用保留自定义地址和缓存选项。
        options = config if isinstance(config, dict) else {}
        if config is None or isinstance(config, dict):
            self.timeout = max(1, min(60, options.get("timeout", 10)))
            self.max_retries = max(1, min(5, options.get("max_retries", 3)))
        else:
            self.timeout = config.timeout_seconds
            self.max_retries = config.max_retries
        self.api_url = options.get("api_url", "https://lab.magiconch.com/api/nbnhhsh/guess")
        self._proxy = proxy if proxy is not None else options.get("proxy") or None
        self._transport = transport
        self._ttl = options.get("cache_ttl", 3600)
        self._cache = AsyncTTLCache[str, tuple[str, ...]](
            maxsize=options.get("cache_size", 1000),
            ttl=self._ttl,
            max_weight=1_000_000,
            weigh=_result_chars,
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
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout
        try:
            async with asyncio.timeout_at(deadline), session_scope(self._transport) as session:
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
                            if response.status not in _RETRYABLE_STATUSES:
                                raise TranslatorAPIError(f"翻译服务拒绝请求 (HTTP {response.status})")
                            retry_after = response.headers.get("Retry-After", "")
                            if retry_after.isdecimal():
                                delay = max(delay, int(retry_after))
                    except (aiohttp.ClientError, TimeoutError):
                        pass
                    if attempt + 1 >= self.max_retries or loop.time() + delay >= deadline:
                        break
                    await asyncio.sleep(delay)
        except (TimeoutError, aiohttp.ClientError, ValueError):
            raise TranslatorAPIError("翻译服务请求失败") from None
        raise TranslatorAPIError("翻译服务暂时不可用")

    async def aclose(self) -> None:
        await self._cache.aclose()
