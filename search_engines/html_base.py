"""仅用于固定域名的搜索结果页。访问结果指向的网页必须走 public_fetch。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import SplitResult
import random
import re

import aiohttp

from ..core.html import decode_html
from ..core.http import read_limited, session_scope
from ..core.urls import normalize_url, parse_http_url
from ..core.workers import run_worker
from .base import BaseSearchEngine
from .protocols import EngineCooldown
from .registry import EngineInput

_T = TypeVar("_T")
_MAX_SERP_BYTES = 4 * 1024 * 1024
_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_RAW_TAGS = ("script", "style", "noscript", "textarea", "title", "template", "iframe", "xmp")
# 用首字母先排除大部分普通标签，避免每个节点都匹配全部分支。
RAW_TAG_INITIALS = "".join(sorted({tag[0] for tag in _RAW_TAGS}))
RAW_TAG_NAMES = "|".join(_RAW_TAGS)
_RAW_OPEN = re.compile(rf"<(?=[!{RAW_TAG_INITIALS}])(!--|(?:{RAW_TAG_NAMES})\b)", re.IGNORECASE | re.ASCII)
_RAW_CLOSE = {tag: re.compile(rf"</{tag}\s*>", re.IGNORECASE) for tag in _RAW_TAGS}
_RAW_CLOSE["!--"] = re.compile("-->")


def css_class(name: str) -> str:
    """在编译好的 XPath 中按完整的 CSS 类名匹配。"""
    return f"contains(concat(' ', normalize-space(@class), ' '), ' {name} ')"


def result_section(html: str, container: re.Pattern[str], *earlier_markers: str) -> str:
    """大页面跳过结果区前的导航，结构不明确时交给完整 DOM 解析。"""
    if len(html) < 8192 or not (match := container.search(html)):
        return html
    start = match.start()
    if start < 8192 or any(html.find(marker, 0, start) >= 0 for marker in earlier_markers):
        return html
    if html.rfind("<", 0, start) > html.rfind(">", 0, start):
        return html
    # 不能把脚本字符串、注释或模板中的 HTML 当作真实结果。
    offset = 0
    while token := _RAW_OPEN.search(html, offset, start):
        closing = _RAW_CLOSE[token[1].lower()].search(html, token.end(), start)
        if not closing:
            return html
        offset = closing.end()
    return html[start:]


def image_url(raw: object, base_url: str) -> str:
    if not isinstance(raw, str):
        return ""
    return normalize_url(raw, base_url if raw.startswith("/") else "")


class HtmlStatusError(OSError):
    def __init__(self, status: int):
        self.status = status
        super().__init__(f"搜索页面返回 HTTP {status}")


class HtmlSearchEngine(BaseSearchEngine):
    _hosts: frozenset[str] = frozenset()

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.headers = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8", "Accept-Language": "en-GB,en;q=0.5"}
        self._agents = self.config.get("user_agents") or (_DEFAULT_USER_AGENT,)
        self._workers = self.config.get("_workers")
        self._transport = self.config.get("_transport")
        self._blocked_until = 0.0

    def _block_until(self, until: float) -> None:
        self._blocked_until = until
        if self.config.get("_raise_api_errors"):
            raise EngineCooldown(until)

    def _approved(self, parts: SplitResult) -> bool:
        return parts.scheme == "https" and parts.hostname in self._hosts and parts.port in {None, 443}

    async def _request_html(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        follow: bool = True,
        max_bytes: int = _MAX_SERP_BYTES,
    ) -> tuple[int, str, str]:
        parsed = parse_http_url(url)
        if not parsed or not self._approved(parsed.parts):
            raise ValueError("搜索页面地址不在引擎允许的范围内")
        request_headers = {
            **self.headers,
            "Referer": f"https://{parsed.parts.netloc}/",
            "User-Agent": random.choice(self._agents),
            **(headers or {}),
        }
        timeout = aiohttp.ClientTimeout(total=self.TIMEOUT, sock_connect=min(5, self.TIMEOUT))
        try:
            async with session_scope(self._transport) as session:
                for _ in range(3):
                    async with session.get(
                        url,
                        headers=request_headers,
                        timeout=timeout,
                        proxy=self.proxy,
                        allow_redirects=False,
                    ) as response:
                        if response.status in _REDIRECTS:
                            destination = parse_http_url(response.headers.get("Location", ""), url)
                            if follow and destination and self._approved(destination.parts):
                                url = destination.url
                                continue
                            return response.status, destination.url if destination else "", ""
                        if response.status != 200:
                            return response.status, url, ""
                        body = await read_limited(response, max_bytes)
                        charset = response.charset
                        break
                else:
                    raise OSError("搜索页面重定向次数过多")
        except aiohttp.ClientError as exc:
            raise OSError(type(exc).__name__) from None
        if len(body) > 65536:
            text = await self._parse_in_worker(decode_html, body, charset)
        else:
            text = decode_html(body, charset)
        return 200, url, text

    async def _get_html(self, url: str, *, headers: dict[str, str] | None = None) -> str:
        status, _, html = await self._request_html(url, headers=headers)
        if status != 200:
            raise HtmlStatusError(status)
        return html

    async def _parse_in_worker(self, parser: Callable[..., _T], *args: Any) -> _T:
        return await run_worker(parser, *args, workers=self._workers)
