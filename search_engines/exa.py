from __future__ import annotations

from typing import Any

from ..core.urls import is_http_url
from .api_base import JsonApiEngine, as_rows, as_text
from .base import SearchResult, tidy_text
from .registry import EngineConfig, EngineInput


class ExaEngine(JsonApiEngine):
    """Return Exa search excerpts without local crawling or synthesis."""

    KEY_HEADER = "x-api-key"
    BASE_URL = "https://api.exa.ai"
    SEARCH_ENDPOINT = "/search"

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.search_type = self.config.get("search_type") or "auto"
        self.include_highlights = self.config.get("include_highlights", True)
        self.include_text = self.config.get("include_text", False)
        self.highlights_max_characters = int(self.config.get("highlights_max_characters", 0))
        self.text_max_characters = int(self.config.get("text_max_characters", 0))
        self.max_age_hours = int(self.config.get("max_age_hours", -2))
        self.livecrawl_timeout_ms = int(self.config.get("livecrawl_timeout_ms", 0))
        self.additional_queries = self._string_list("additional_queries")
        if self.search_type not in ("auto", "lite", "deep-lite", "deep"):
            raise ValueError("Exa search_type must be auto, lite, deep-lite, or deep.")
        if not 0 <= self.highlights_max_characters <= 1_000_000:
            raise ValueError("Exa highlights_max_characters must be between 0 and 1000000.")
        if not 0 <= self.text_max_characters <= 1_000_000:
            raise ValueError("Exa text_max_characters must be between 0 and 1000000.")
        if not -2 <= self.max_age_hours <= 720:
            raise ValueError("Exa max_age_hours must be -2 (unset), -1 (cached), or 0 through 720.")
        if not 0 <= self.livecrawl_timeout_ms <= 90_000:
            raise ValueError("Exa livecrawl_timeout_ms must be between 0 and 90000.")
        if len(self.additional_queries) > 10:
            raise ValueError("Exa additional_queries accepts at most 10 queries.")
        if self.additional_queries and self.search_type not in ("deep-lite", "deep"):
            raise ValueError("Exa additional_queries requires deep-lite or deep search_type.")
        if self.search_type == "lite" and (self.max_age_hours != -2 or self.livecrawl_timeout_ms != 0):
            raise ValueError("Exa lite does not support max_age_hours or livecrawl_timeout_ms.")
        self._base_payload = self._prepare_options()

    def _string_list(self, field: str) -> list[str]:
        value = self.config.get(field)
        if value is None:
            return []
        if isinstance(self.config, EngineConfig) and isinstance(value, tuple):
            return list(value)
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"Exa {field} must be a list of strings.")
        return list(dict.fromkeys(item.strip() for item in value if item.strip()))

    def _build_payload(self, query: str, limit: int) -> dict[str, Any]:
        return {**self._base_payload, "query": query, "numResults": limit}

    def _prepare_options(self) -> dict[str, Any]:
        contents: dict[str, Any] = {"highlights": self.include_highlights}
        if self.include_highlights:
            highlight_options: dict[str, Any] = {}
            highlights_query = str(self.config.get("highlights_query") or "").strip()
            if highlights_query:
                highlight_options["query"] = highlights_query
            if self.highlights_max_characters:
                highlight_options["maxCharacters"] = self.highlights_max_characters
            if highlight_options:
                contents["highlights"] = highlight_options
        if self.include_text:
            contents["text"] = {"maxCharacters": self.text_max_characters} if self.text_max_characters else True
        if self.max_age_hours != -2:
            contents["maxAgeHours"] = self.max_age_hours
        if self.livecrawl_timeout_ms:
            contents["livecrawlTimeout"] = self.livecrawl_timeout_ms

        payload: dict[str, Any] = {"type": self.search_type, "contents": contents}
        for config_field, api_field in (
            ("category", "category"),
            ("start_published_date", "startPublishedDate"),
            ("end_published_date", "endPublishedDate"),
            ("user_location", "userLocation"),
            ("objective", "objective"),
        ):
            value = self.config.get(config_field)
            if isinstance(value, str) and value.strip():
                payload[api_field] = value.strip()
        for config_field, api_field in (("include_domains", "includeDomains"), ("exclude_domains", "excludeDomains")):
            domains = self._string_list(config_field)
            if len(domains) > 1200:
                raise ValueError(f"Exa {config_field} accepts at most 1200 entries.")
            if domains:
                payload[api_field] = domains
        if self.config.get("moderation", False):
            payload["moderation"] = True
        if self.additional_queries:
            payload["additionalQueries"] = self.additional_queries
        return payload

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = as_text(query)
        if not query:
            return []
        limit = self._limit(num_results)
        data = await self._request_json(self.BASE_URL + self.SEARCH_ENDPOINT, payload=self._build_payload(query, limit))
        if not isinstance(data, dict):
            return []
        results: list[SearchResult] = []
        seen: set[str] = set()
        for item in as_rows(data.get("results")):
            if not isinstance(item, dict):
                continue
            url = as_text(item.get("url"))
            if url in seen or not is_http_url(url):
                continue
            title = tidy_text(item.get("title")) or url
            text = as_text(item.get("text"))
            content = text
            if not self.include_text or not text:
                highlights = (as_text(value) for value in as_rows(item.get("highlights")))
                content = "\n".join(filter(None, highlights)) or text
            preview = tidy_text(content[:500])
            seen.add(url)
            results.append(SearchResult(title, url, preview, abstract=preview, content=content, rank=len(results)))
            if len(results) == limit:
                break
        return results
