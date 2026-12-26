"""反向以图搜图引擎共用数据结构与工具函数。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import unquote_plus, urlsplit

from lxml import etree

from ...core.image_media import compute_image_hash, detect_image_mime_and_ext, verify_image_data
from ...core.urls import is_http_url

__all__ = [
    "ReverseImageEngine", "ReverseImageMatch", "ReverseImageOutput", "compute_image_hash", "deduplicate_matches",
    "detect_image_mime_and_ext", "extract_domain", "is_bing_internal_url", "is_google_internal_url",
    "is_host_in", "is_yandex_internal_url", "json_attributes", "normalize_match_url", "parse_cookie_header",
    "verify_image_data",
]

# 明确过滤的追踪查询参数（保持返回给 Planner / ContentFetcher 的 URL 干净）
_TRACKING_QUERY_KEYS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "fbclid",
        "gclid",
        "yclid",
    }
)

# 搜索结果中需要剔除的引擎自有内部域名
_GOOGLE_INTERNAL_HOSTS = (
    "google.com",
    "google.co.jp",
    "google.com.hk",
    "google.com.tw",
    "google.co.uk",
    "google.co.kr",
    "google.de",
    "google.fr",
    "gstatic.com",
    "googleapis.com",
    "googleusercontent.com",
    "g.co",
)

_YANDEX_INTERNAL_HOSTS = (
    "yandex.com",
    "yandex.ru",
    "yandex.net",
    "ya.ru",
    "yastatic.net",
)

_BING_INTERNAL_HOSTS = (
    "bing.com",
    "bing.net",
    "msn.com",
    "microsoft.com",
    "live.com",
)


@dataclass(slots=True)
class ReverseImageMatch:
    """单条以图搜图关联页面结果。"""

    title: str
    url: str
    source: str = ""
    snippet: str = ""
    content: str = ""


@dataclass(slots=True)
class ReverseImageOutput:
    """单个以图搜图引擎的标准化输出。"""

    engine: str
    matches: list[ReverseImageMatch] = field(default_factory=list)
    ai_overview: str = ""
    tags: list[str] = field(default_factory=list)
    captcha_triggered: bool = False
    error: str = ""

    @property
    def has_useful_data(self) -> bool:
        return bool(self.matches or self.ai_overview.strip() or self.tags)


class ReverseImageEngine(Protocol):
    engine: str
    enabled: bool

    async def search(
        self, *, image_bytes: bytes | None = None, image_url: str = "", max_results: int = 8
    ) -> ReverseImageOutput: ...

    async def aclose(self) -> None: ...


def normalize_match_url(url: str) -> str:
    """拒绝异常地址；删除追踪字段时保留其余转义字符、顺序与签名。"""
    raw = (url or "").strip()
    if not is_http_url(raw):
        return ""
    parsed = urlsplit(raw)
    if not parsed.query:
        return raw
    parts = parsed.query.split("&")
    kept = [part for part in parts if unquote_plus(part.partition("=")[0]).lower() not in _TRACKING_QUERY_KEYS]
    return raw if len(kept) == len(parts) else parsed._replace(query="&".join(kept)).geturl()


def extract_domain(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").rstrip(".").removeprefix("www.")
    except ValueError:
        return ""


def is_host_in(url: str, blocked_hosts: tuple[str, ...]) -> bool:
    host = extract_domain(url)
    return not host or any(host == site or host.endswith("." + site) for site in blocked_hosts)


def json_attributes(html_text: str, attr: str, fields: tuple[str, ...]) -> Iterator[dict[str, Any]]:
    """逐个读取属性中的结构化数据，单个坏卡片不影响后续结果。"""
    root = etree.HTML(html_text, parser=etree.HTMLParser(no_network=True))
    if root is None:
        return
    for el in root.iterfind(f".//*[@{attr}]"):
        raw = el.get(attr)
        if not raw or not any(field in raw for field in fields):
            continue
        try:
            value = json.loads(raw)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict):
            yield value


def is_google_internal_url(url: str) -> bool:
    return is_host_in(url, _GOOGLE_INTERNAL_HOSTS)


def is_yandex_internal_url(url: str) -> bool:
    return is_host_in(url, _YANDEX_INTERNAL_HOSTS)


def is_bing_internal_url(url: str) -> bool:
    return is_host_in(url, _BING_INTERNAL_HOSTS)


def parse_cookie_header(cookie_str: str, *, domain: str = ".google.com") -> list[dict[str, Any]]:
    """将浏览器复制的 Cookie 头字符串解析为 Playwright add_cookies 结构。"""
    raw = (cookie_str or "").strip()
    if raw.lower().startswith("cookie:"):
        raw = raw[7:].strip()
    if not raw:
        return []

    cookies: list[dict[str, Any]] = []
    seen: set[str] = set()
    for part in raw.split(";"):
        chunk = part.strip()
        if not chunk or "=" not in chunk:
            continue
        name, value = chunk.split("=", 1)
        name = name.strip()
        value = value.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        cookies.append(
            {
                "name": name,
                "value": value,
                "domain": domain,
                "path": "/",
                "secure": name.startswith(("__Secure-", "__Host-")),
            }
        )
    return cookies


def deduplicate_matches(matches: list[ReverseImageMatch], limit: int) -> list[ReverseImageMatch]:
    """按归一化 URL 去重并截断至指定条数。"""
    if limit <= 0:
        return []
    result: list[ReverseImageMatch] = []
    seen_urls: set[str] = set()
    for item in matches:
        cleaned_url = normalize_match_url(item.url)
        if not cleaned_url or cleaned_url in seen_urls:
            continue
        seen_urls.add(cleaned_url)
        source = (item.source or "").strip() or extract_domain(cleaned_url)
        title = " ".join((item.title or "").split()) or source or cleaned_url
        snippet = " ".join((item.snippet or "").split())
        result.append(
            ReverseImageMatch(
                title=title,
                url=cleaned_url,
                source=source,
                snippet=snippet,
                content=item.content,
            )
        )
        if len(result) >= limit:
            break
    return result
