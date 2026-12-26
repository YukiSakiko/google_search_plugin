import random
import unicodedata
from dataclasses import dataclass
from typing import Any

from ..core.urls import is_http_url, normalize_url

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/92.0.4515.131 Safari/537.36",
    "Accept": "*/*",
    "Connection": "keep-alive",
    "Accept-Language": "en-GB,en;q=0.5",
}


def load_api_keys(config: dict[str, Any]) -> list[str]:
    """仅读取配置中的密钥，去除空项、首尾空白和重复值。"""
    values = config.get("api_keys")
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        return []
    return list(dict.fromkeys(key.strip() for key in values if isinstance(key, str) and key.strip()))


class ApiKeyMixin:
    api_keys: list[str]

    def _init_api_keys(self, config: dict[str, Any]) -> None:
        self.api_keys = load_api_keys(config)

    def has_api_keys(self) -> bool:
        return bool(self.api_keys)

    def _pick_api_key(self) -> str | None:
        if not self.api_keys:
            return None
        return random.choice(self.api_keys)

    def _iter_api_keys(self) -> list[str]:
        if not self.api_keys:
            return []
        return random.sample(self.api_keys, k=len(self.api_keys))


def mask_api_key(api_key: str | None) -> str:
    return "<configured>" if api_key else "<empty>"


def tidy_text(text: str) -> str:
    """规范化标题和摘要中的空白，保留直接返回给 Planner 的原始正文。"""
    if not isinstance(text, str) or not text:
        return ""
    text = unicodedata.normalize("NFC", text).replace("\u200b", " ").replace("\u2060", " ")
    return " ".join(text.split())


@dataclass(slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    abstract: str = ""
    rank: int = 0
    content: str = ""
    published_at: str = ""


class BaseSearchEngine:
    """搜索引擎基类"""

    config: dict[str, Any]
    TIMEOUT: int
    max_results: int
    headers: dict[str, str]
    proxy: str | None

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        timeout = self.config.get("timeout", 10)
        self.TIMEOUT = timeout if timeout > 0 else 10
        self.max_results = max(self.config.get("max_results", 10), 1)
        self.headers = HEADERS.copy()
        self.proxy = self.config.get("proxy")

    tidy_text = staticmethod(tidy_text)
    _is_valid_url = staticmethod(is_http_url)
    _normalize_url = staticmethod(normalize_url)
