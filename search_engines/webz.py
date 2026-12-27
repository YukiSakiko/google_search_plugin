from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
import os

from ..core.urls import is_http_url
from .api_base import JsonApiEngine, as_rows, as_text
from .base import SearchResult, tidy_text
from .registry import EngineConfig, EngineInput

_MAX_QUERY_CHARS = 750
_MAX_QUERY_WORDS = 100
_MAX_K = 100
_MAX_DAYS = 30
_TOKEN_ENV_NAME = "WEBZ_API_TOKEN"
_SENTIMENTS = frozenset({"positive", "negative", "neutral"})


class WebzEngine(JsonApiEngine):
    """Search recent news through the Webz.io News Search API.

    The request is ``POST https://api.webz.io/api/news/context``. There is no
    ``days`` field; a day window is sent as ``filters.published_from``.
    """

    KEY_HEADER = "Authorization"
    KEY_PREFIX = "Bearer "
    BASE_URL = "https://api.webz.io"
    SEARCH_ENDPOINT = "/api/news/context"

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.days = self._clamp_days(self.config.get("days", _MAX_DAYS))
        self.language = self._clean_token(self.config.get("language"), lower=True)
        self.country = self._clean_country(self.config.get("country"))
        self.sentiment = self._clean_sentiment(self.config.get("sentiment"))
        self.domains = self._string_list("domains")
        self.tickers = list(dict.fromkeys(item.upper() for item in self._string_list("tickers")))

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = as_text(query)
        if not query or len(query) > _MAX_QUERY_CHARS or len(query.split()) > _MAX_QUERY_WORDS:
            return []
        payload = self._build_payload(query, num_results)
        data = await self._request_json(self.BASE_URL + self.SEARCH_ENDPOINT, payload=payload)
        return self._parse_results(data, payload["k"])

    def has_api_keys(self) -> bool:
        return super().has_api_keys() or bool(self._env_token())

    def _iter_api_keys(self) -> list[str]:
        # 兼容 4.x 文档中的环境变量。已配置密钥时绝不改用环境凭据。
        if self._api_keys:
            return super()._iter_api_keys()
        token = self._env_token()
        return [token] if token else []

    @staticmethod
    def _env_token() -> str:
        return os.environ.get(_TOKEN_ENV_NAME, "").strip()

    def _build_payload(self, query: str, num_results: int) -> dict[str, Any]:
        limit = self._limit(num_results, _MAX_K)
        filters: dict[str, Any] = {"published_from": self._published_from()}
        if self.language:
            filters["language"] = [self.language]
        if self.country:
            filters["country"] = [self.country]
        if self.sentiment:
            filters["sentiment"] = [self.sentiment]
        if self.domains:
            filters["domain"] = list(self.domains)
        if self.tickers:
            filters["ticker"] = list(self.tickers)
        return {"query": query, "k": limit, "filters": filters}

    def _published_from(self) -> str:
        current = datetime.now(UTC)
        return (current - timedelta(days=self.days)).date().isoformat()

    def _parse_results(self, data: Any, limit: int) -> list[SearchResult]:
        if not isinstance(data, dict):
            return []
        results: list[SearchResult] = []
        seen: set[str] = set()
        for item in as_rows(data.get("results")):
            if not isinstance(item, dict) or not isinstance(item.get("article"), dict):
                continue
            article = item["article"]
            url = as_text(article.get("url"))
            if url in seen or not is_http_url(url):
                continue
            title = tidy_text(article.get("title")) or url
            chunk = item.get("chunk")
            excerpt = as_text(chunk.get("text")) if isinstance(chunk, dict) else ""
            content = excerpt or as_text(article.get("summary"))
            seen.add(url)
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=content,
                    abstract=content,
                    rank=len(results),
                    content=content,
                    published_at=as_text(article.get("published_at")),
                )
            )
            if len(results) == limit:
                break
        return results

    def _string_list(self, field: str) -> list[str]:
        value = self.config.get(field) or []
        if isinstance(self.config, EngineConfig) and isinstance(value, tuple):
            return list(value)
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        try:
            tokens = dict.fromkeys(map(str.strip, value))
        except TypeError:
            # 独立调用允许混合列表，只保留其中的文本。
            tokens = dict.fromkeys(item.strip() for item in value if isinstance(item, str))
        tokens.pop("", None)
        return list(tokens)

    @staticmethod
    def _clean_token(value: Any, *, lower: bool) -> str:
        if not isinstance(value, str):
            return ""
        token = value.strip()
        return token.lower() if lower else token

    @classmethod
    def _clean_country(cls, value: Any) -> str:
        if value is not None and not isinstance(value, str):
            raise ValueError("国家或地区必须是两位英文字母")
        token = cls._clean_token(value, lower=False).upper()
        if token and (len(token) != 2 or not token.isascii() or not token.isalpha()):
            raise ValueError("国家或地区必须是两位英文字母")
        return token

    @classmethod
    def _clean_sentiment(cls, value: Any) -> str:
        token = cls._clean_token(value, lower=True)
        if token in {"", "auto"}:
            return ""
        if token not in _SENTIMENTS:
            raise ValueError("Webz sentiment must be auto, positive, negative, or neutral.")
        return token

    @staticmethod
    def _clamp_days(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            return _MAX_DAYS
        return max(0, min(value, _MAX_DAYS))
