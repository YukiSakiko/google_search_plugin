"""不同搜索能力的最小接口。独立引擎保留原来的调用方式。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast

if TYPE_CHECKING:
    from .base import SearchResult

DeliveryMode = Literal["direct_answer", "direct", "summarize"]


class EngineCooldown(Exception):
    """服务明确要求稍后再试，搜索链按照同一单调时钟截止时间暂停该引擎。"""

    def __init__(self, until: float) -> None:
        super().__init__(until)
        self.until = until


class SearchEngine(Protocol):
    async def search(self, query: str, num_results: int) -> list[SearchResult]: ...


class ImageSearchEngine(Protocol):
    async def search_images(self, query: str, num_results: int) -> list[dict[str, str]]: ...


class TopicSearchEngine(SearchEngine, Protocol):
    async def search(self, query: str, num_results: int, *, topic: str | None = None) -> list[SearchResult]: ...


@dataclass(frozen=True, slots=True)
class SearchRequest:
    query: str
    num_results: int
    topic: str | None = None

    async def execute(self, engine: SearchEngine, *, supports_topic: bool) -> list[SearchResult]:
        if supports_topic:
            return await cast(TopicSearchEngine, engine).search(self.query, self.num_results, topic=self.topic)
        return await engine.search(self.query, self.num_results)
