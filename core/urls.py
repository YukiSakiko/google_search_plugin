"""HTTP 地址的语法校验。发起请求前还须逐跳校验解析出的公网 IP。"""

from __future__ import annotations

from typing import NamedTuple
from urllib.parse import SplitResult, parse_qs, urljoin, urlsplit
import base64
import binascii
import re

_UNSAFE_CHAR = re.compile(r"[\s\x00-\x1f\x7f\\]")
_ABSOLUTE_HTTP = re.compile(r"https?://", re.IGNORECASE)
_BING_TOKEN = re.compile(r"[a-zA-Z0-9_-]+={0,2}")


class ParsedUrl(NamedTuple):
    """url 保留原文中的转义和空分隔符，parts 供后续域名及路径判断复用。"""

    url: str
    parts: SplitResult


def _http_parts(text: object) -> SplitResult | None:
    if not isinstance(text, str) or not text or _UNSAFE_CHAR.search(text):
        return None
    try:
        parts = urlsplit(text)
        if (
            parts.scheme in {"http", "https"}
            and bool(parts.hostname)
            and parts.username is None
            and "%" not in parts.netloc
            and parts.port != 0
            and not parts.netloc.endswith(":")
        ):
            return parts
    except ValueError:
        return None
    return None


def is_http_url(text: object) -> bool:
    return _http_parts(text) is not None


def parse_http_url(raw: object, base_url: str = "") -> ParsedUrl | None:
    if not isinstance(raw, str) or not raw:
        return None
    if base_url and not _ABSOLUTE_HTTP.match(raw):
        # urljoin 会丢掉部分控制字符，拼接前先拒绝这些输入。
        if _UNSAFE_CHAR.search(raw):
            return None
        try:
            raw = urljoin(base_url, raw)
        except ValueError:
            return None
    parts = _http_parts(raw)
    return ParsedUrl(raw, parts) if parts else None


def normalize_url(raw: str, base_url: str = "") -> str:
    """仅补全相对地址，保留查询串、路径中的转义字符及签名。"""
    parsed = parse_http_url(raw, base_url)
    return parsed.url if parsed else ""


def parse_bing_redirect(raw: object) -> ParsedUrl | None:
    """还原 Bing 网页和图片卡片的跳转地址，拒绝畸形或不完整的目标。"""
    if not isinstance(raw, str):
        return None
    parsed = parse_http_url(raw, "https://www.bing.com" if raw.startswith(("/ck/a?", "//")) else "")
    if not parsed:
        return None
    parts = parsed.parts
    host = parts.hostname or ""
    if not (host == "bing.com" or host.endswith(".bing.com")) or parts.path.rstrip("/") != "/ck/a":
        return parsed
    # 只解析最外层查询串，不能提前把目标中的 %26 或 %23 还原成分隔符。
    try:
        target = parse_qs(parts.query, max_num_fields=128).get("u", [""])[0]
    except ValueError:
        return None
    if target.startswith("a1"):
        token = target[2:]
        if not _BING_TOKEN.fullmatch(token):
            return None
        try:
            target = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
        except (binascii.Error, UnicodeError):
            return None
    return parse_http_url(target)


def decode_bing_redirect(raw: str) -> str:
    parsed = parse_bing_redirect(raw)
    return parsed.url if parsed else ""
