"""HTTP 地址的语法校验。发起请求前还须逐跳校验解析出的公网 IP。"""

from __future__ import annotations

import base64
import binascii
import re
from urllib.parse import parse_qs, urljoin, urlsplit

_UNSAFE_CHAR = re.compile(r"[\s\x00-\x1f\x7f\\]")


def is_http_url(text: object) -> bool:
    if not isinstance(text, str) or not text or _UNSAFE_CHAR.search(text):
        return False
    try:
        parts = urlsplit(text)
        return (
            parts.scheme in {"http", "https"}
            and bool(parts.hostname)
            and parts.username is None
            and "%" not in parts.netloc
            and parts.port != 0
            and not parts.netloc.endswith(":")
        )
    except ValueError:
        return False


def normalize_url(raw: str, base_url: str = "") -> str:
    """仅补全相对地址，保留查询串、路径中的转义字符及签名。"""
    if not isinstance(raw, str) or not raw or _UNSAFE_CHAR.search(raw):
        return ""
    try:
        url = urljoin(base_url, raw) if base_url else raw
    except ValueError:
        return ""
    return url if is_http_url(url) else ""


def decode_bing_redirect(raw: str) -> str:
    """还原 Bing 网页和图片卡片的跳转地址，拒绝畸形或不完整的目标。"""
    if not isinstance(raw, str):
        return ""
    url = normalize_url(raw, "https://www.bing.com" if raw.startswith(("/ck/a?", "//")) else "")
    if not url:
        return ""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if not (host == "bing.com" or host.endswith(".bing.com")) or parts.path.rstrip("/") != "/ck/a":
        return url
    # 只解析最外层查询串，不能提前把目标中的 %26 或 %23 还原成分隔符。
    try:
        target = parse_qs(parts.query, max_num_fields=128).get("u", [""])[0]
    except ValueError:
        return ""
    if target.startswith("a1"):
        token = target[2:]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+={0,2}", token):
            return ""
        try:
            target = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
        except (binascii.Error, UnicodeError):
            return ""
    return normalize_url(target)
