from dataclasses import dataclass
from typing import Any
import math
import random
import unicodedata

from ..core.urls import is_http_url, normalize_url
from .registry import EngineConfig, EngineInput

IMAGE_CANDIDATE_BATCH_SIZE = 8


def result_limit(requested: int, configured: int, cap: int = 100) -> int:
    """只有正整数能覆盖请求条数，尤其不能把 True 发送为 JSON 布尔值。"""
    limit = requested if type(requested) is int and requested > 0 else configured
    return max(1, min(limit, configured, cap))


def image_candidate_limit(web_limit: int, requested: int | None = None) -> int:
    """图片下载需要备用链接，网页条数较少时仍允许取满一批候选。"""
    maximum = min(100, max(IMAGE_CANDIDATE_BATCH_SIZE, web_limit))
    if requested is None:
        return maximum
    return min(requested, maximum) if type(requested) is int and requested > 0 else max(1, min(web_limit, maximum))


def load_api_keys(config: dict[str, Any]) -> list[str]:
    """仅读取配置中的密钥，去除空项、首尾空白和重复值。"""
    values = config.get("api_keys")
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        return []
    return list(dict.fromkeys(key.strip() for key in values if isinstance(key, str) and key.strip()))


class ApiKeyMixin:
    _api_keys: tuple[str, ...]

    def _init_api_keys(self, config: EngineInput) -> None:
        self._api_keys = config.api_keys if isinstance(config, EngineConfig) else tuple(load_api_keys(config))

    @property
    def api_keys(self) -> list[str]:
        """独立调用保留列表接口，修改返回值不会改变运行中的密钥。"""
        return list(self._api_keys)

    def has_api_keys(self) -> bool:
        return bool(self._api_keys)

    def _iter_api_keys(self) -> list[str]:
        if not self._api_keys:
            return []
        return random.sample(self._api_keys, k=len(self._api_keys))


def mask_api_key(api_key: str | None) -> str:
    return "<configured>" if api_key else "<empty>"


def tidy_text(text: str) -> str:
    """规范化标题和摘要中的空白，保留直接返回给 Planner 的原始正文。"""
    if not isinstance(text, str) or not text:
        return ""
    if not text.isascii():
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

    config: EngineInput
    TIMEOUT: float
    max_results: int
    proxy: str | None

    def __init__(self, config: EngineInput | None = None) -> None:
        self.config = config or {}
        timeout = self.config.get("timeout") or 10
        self.TIMEOUT = timeout if math.isfinite(timeout) and timeout > 0 else 10
        self.max_results = min(100, max(self.config.get("max_results", 10), 1))
        self.proxy = self.config.get("proxy") or None

    def _limit(self, requested: int) -> int:
        return result_limit(requested, self.max_results)

    tidy_text = staticmethod(tidy_text)
    _is_valid_url = staticmethod(is_http_url)
    _normalize_url = staticmethod(normalize_url)
