"""供搜索引擎契约测试使用的 aiohttp 分块响应。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from unittest.mock import MagicMock
import json


def response_context(
    body: object = None,
    status: int = 200,
    *,
    raw: str | bytes | None = None,
    headers: dict[str, str] | None = None,
    reader: Callable[[], Awaitable[str]] | None = None,
) -> MagicMock:
    data = json.dumps(body) if raw is None else raw
    wire = data.encode() if isinstance(data, str) else data

    async def chunks(size):
        payload = (await reader()).encode() if reader else wire
        for start in range(0, len(payload), size):
            yield payload[start : start + size]

    response = MagicMock(status=status, headers=headers or {}, content_length=None if reader else len(wire))
    response.content.iter_chunked.side_effect = chunks
    context = MagicMock()
    context.__aenter__.return_value = response
    return context


def session_context(*responses: MagicMock | Exception) -> tuple[MagicMock, MagicMock]:
    session = MagicMock()
    replies = iter(responses)
    session.post.side_effect = replies
    session.get.side_effect = replies
    context = MagicMock()
    context.__aenter__.return_value = session
    return context, session
