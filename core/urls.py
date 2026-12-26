"""HTTP 地址的语法校验。发起请求前还须逐跳校验解析出的公网 IP。"""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit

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
