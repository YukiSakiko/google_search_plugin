"""JSON 搜索接口共用的请求预算、密钥轮换与响应读取。"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any
import asyncio
import json
import logging
import math
import time

import aiohttp

from ..core.http import read_limited, session_scope
from ..core.urls import parse_http_url
from ..core.workers import run_worker
from .base import ApiKeyMixin, result_limit
from .protocols import EngineCooldown
from .registry import EngineInput

_MAX_JSON_BYTES = 4 * 1024 * 1024


def as_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def as_rows(value: Any) -> list:
    return value if isinstance(value, list) else []


def _retry_delay(status: int, retry_after: str | None) -> float:
    if status in (401, 403):
        return 1800
    if status == 402:
        return 600
    if retry_after:
        try:
            if retry_after.isascii() and retry_after.isdigit():
                seconds = int(retry_after)
            else:
                seconds = (parsedate_to_datetime(retry_after) - datetime.now(UTC)).total_seconds()
            return max(1, min(600, seconds))
        except (ValueError, TypeError, OverflowError):
            pass
    return 60


class ProviderUnavailable(Exception):
    """传输或响应协议故障，供引擎链区分正常的空搜索。"""


class JsonApiEngine(ApiKeyMixin):
    """只向显式配置的服务端点发送凭据，不跟随重定向。"""

    ALLOW_ANONYMOUS = False
    KEY_HEADER: str | None = "X-API-Key"
    KEY_PREFIX = ""
    KEY_STATUSES = frozenset({401, 402, 403, 429})
    SHARED_QUOTA_STATUSES: frozenset[int] = frozenset()

    def __init__(self, config: EngineInput | None = None) -> None:
        self.config = config or {}
        self._init_api_keys(self.config)
        timeout = float(self.config.get("timeout") or 10)
        self.TIMEOUT = timeout if math.isfinite(timeout) and timeout > 0 else 10.0
        self.max_results = max(1, int(self.config.get("max_results", 10)))
        self.proxy = self.config.get("proxy") or None
        self._key_cooldowns: dict[str, float] = {}
        self._all_keys_retry_at = 0.0
        self._quota_retry_at = 0.0
        self._logger = logging.getLogger(type(self).__module__)

    def _limit(self, requested: int, cap: int = 100) -> int:
        return result_limit(requested, self.max_results, cap)

    def _provider_failure(self, reason: str) -> None:
        """独立调用保留空结果契约，搜索链需要区分服务故障与正常未命中。"""
        self._logger.warning("%s %s", type(self).__name__, reason)
        if self.config.get("_raise_api_errors"):
            raise ProviderUnavailable

    def _available_keys(self) -> list[str | None]:
        now = time.monotonic()
        if self._quota_retry_at > now or (self._key_cooldowns and self._all_keys_retry_at > now):
            return []
        candidates: list[str | None] = list(self._iter_api_keys())
        if not candidates and self.ALLOW_ANONYMOUS and not self.has_api_keys():
            candidates = [None]
        if self._key_cooldowns:
            active = set(candidates)
            self._key_cooldowns = {k: t for k, t in self._key_cooldowns.items() if k in active and t > now}
            candidates = [k for k in candidates if k not in self._key_cooldowns]
        return candidates

    def _cool_down(self, key: str | None, status: int, retry_after: str | None) -> bool:
        """返回能否继续尝试其他密钥。公共接口及组织配额不随密钥变化。"""
        until = time.monotonic() + _retry_delay(status, retry_after)
        if key is None or status in self.SHARED_QUOTA_STATUSES:
            self._quota_retry_at = max(self._quota_retry_at, until)
        else:
            self._key_cooldowns[key] = max(self._key_cooldowns.get(key, 0), until)
            if len(self._key_cooldowns) == len(self._api_keys):
                self._all_keys_retry_at = min(self._key_cooldowns.values())
        retry_at = max(self._quota_retry_at, self._all_keys_retry_at)
        if retry_at <= time.monotonic():
            return True
        if self.config.get("_raise_api_errors"):
            raise EngineCooldown(retry_at)
        return False

    async def _request_json(
        self,
        url: str,
        *,
        payload: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        batch_session: aiohttp.ClientSession | None = None,
    ) -> Any:
        keys = self._available_keys()
        if not keys:
            return None
        endpoint = parse_http_url(url)
        if not endpoint or endpoint.parts.scheme != "https" or "?" in url or "#" in url:
            self._logger.warning("%s 服务地址不合法，已跳过请求", type(self).__name__)
            return None

        # 整轮密钥共用一个截止时间，单次请求仅单独约束建连耗时。
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=min(self.TIMEOUT, 5))
        scope = (
            nullcontext(batch_session) if batch_session is not None else session_scope(self.config.get("_transport"))
        )
        try:
            async with asyncio.timeout(self.TIMEOUT):
                async with scope as session:
                    for key in keys:
                        # 另一并发请求可能刚刚标记了下一把密钥。
                        now = time.monotonic()
                        if self._quota_retry_at > now:
                            return None
                        if key and self._key_cooldowns.get(key, 0) > now:
                            continue
                        request_headers = {"Accept": "application/json", **(headers or {})}
                        body = payload
                        if key and self.KEY_HEADER:
                            request_headers[self.KEY_HEADER] = self.KEY_PREFIX + key
                        elif key:
                            body = {**(payload or {}), "api_key": key}
                        options = {
                            "headers": request_headers,
                            "allow_redirects": False,
                            "proxy": self.proxy,
                            "timeout": timeout,
                        }
                        request = (
                            session.get(url, params=params, **options)
                            if params is not None
                            else session.post(url, json=body, **options)
                        )
                        async with request as response:
                            status = response.status
                            if not 200 <= status < 300:
                                self._logger.warning("%s 请求失败，HTTP %d", type(self).__name__, status)
                                if status in self.KEY_STATUSES:
                                    if self._cool_down(key, status, response.headers.get("Retry-After")):
                                        continue
                                    return None
                                if status >= 500 and self.config.get("_raise_api_errors"):
                                    raise ProviderUnavailable
                                return None
                            raw = await read_limited(response, _MAX_JSON_BYTES)
                        break
                    else:
                        return None
                if len(raw) > 128 * 1024:
                    data = await run_worker(json.loads, raw, workers=self.config.get("_workers"))
                else:
                    data = json.loads(raw)
                if isinstance(data, dict) and (data.get("error") or data.get("type") == "error"):
                    self._provider_failure("返回了业务错误")
                    return None
                return data
        except (aiohttp.ClientError, OSError, ValueError, RuntimeError) as exc:
            self._logger.warning("%s 请求失败，%s", type(self).__name__, type(exc).__name__)
            if self.config.get("_raise_api_errors"):
                raise ProviderUnavailable from None
            return None
