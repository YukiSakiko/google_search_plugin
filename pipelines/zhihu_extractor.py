"""仅向已知的知乎 HTTPS 页面发送配置的 Cookie。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, NamedTuple
from urllib.parse import urljoin, urlsplit

from ..core.html import extract_fragment
from ..core.urls import is_http_url
from ..core.workers import WorkerPool, run_worker

logger = logging.getLogger(__name__)
_QUESTION_HOSTS = {"www.zhihu.com", "zhihu.com", "m.zhihu.com"}
_ARTICLE_HOST = "zhuanlan.zhihu.com"
_ZHIHU_HOSTS = _QUESTION_HOSTS | {_ARTICLE_HOST}
_QUESTION = re.compile(r"/question/([0-9]+)(?:/answer/([0-9]+))?/?")
_ARTICLE = re.compile(r"/p/([0-9]+)/?")
_SCRIPT = re.compile(r"""<script\b[^>]{0,1024}\sid\s*=\s*['"]js-initialData['"][^>]{0,1024}>""", re.IGNORECASE)
_SCRIPT_BYTES = re.compile(_SCRIPT.pattern.encode("ascii"), re.IGNORECASE)
_MAX_ZHIHU_BYTES = 4 * 1024 * 1024


def is_zhihu_url(url: str) -> bool:
    if not is_http_url(url):
        return False
    parts = urlsplit(url)
    return parts.hostname in _ZHIHU_HOSTS and parts.port in (
        None,
        443 if parts.scheme == "https" else 80,
    )


class _Target(NamedTuple):
    kind: str
    entity_id: str
    answer_id: str | None = None


def _parse_zhihu_target(url: str) -> _Target | None:
    if not isinstance(url, str) or ("/question/" not in url and "/p/" not in url) or not is_zhihu_url(url):
        return None
    parts = urlsplit(url)
    if parts.hostname == _ARTICLE_HOST:
        match = _ARTICLE.fullmatch(parts.path)
        return _Target("article", match[1]) if match else None
    match = _QUESTION.fullmatch(parts.path)
    if not match:
        return None
    return _Target("answer" if match[2] else "question", match[1], match[2])


def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _curl_imports():
    from curl_cffi import CurlOpt, requests

    return CurlOpt, requests


class ZhihuExtractor:
    def __init__(
        self,
        *,
        zhihu_cookies: str,
        content_timeout: int = 10,
        max_content_length: int = 3000,
        proxy: str = "",
        workers: WorkerPool | None = None,
    ) -> None:
        self._cookies = (zhihu_cookies or "").strip()
        self._timeout = content_timeout if content_timeout > 0 else 10
        self._max_length = min(max_content_length, 50_000) if max_content_length > 0 else 50_000
        self._proxy = (proxy or "").strip()
        self._workers = workers
        self._session = None
        self._closed = False

    @property
    def enabled(self) -> bool:
        return bool(self._cookies) and not re.search(r"[\x00-\x1f\x7f]", self._cookies)

    def can_handle(self, url: str) -> bool:
        return not self._closed and _parse_zhihu_target(url) is not None and self.enabled

    async def aclose(self) -> None:
        self._closed = True
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def fetch(self, url: str) -> str | None:
        if self._closed or not (target := _parse_zhihu_target(url)) or not self.enabled:
            return None
        parts = urlsplit(url)
        host = "www.zhihu.com" if parts.hostname == "zhihu.com" else parts.hostname
        current = f"https://{host}{parts.path}"
        try:
            async with asyncio.timeout(self._timeout):
                for _ in range(4):
                    status, location, body = await self._request(current)
                    if status in {301, 302, 303, 307, 308}:
                        redirect = urljoin(current, location) if location else ""
                        if not redirect.startswith("https://") or _parse_zhihu_target(redirect) != target:
                            logger.warning("知乎跳转至登录页或未授权的地址，已停止访问")
                            return None
                        parts = urlsplit(redirect)
                        current = (
                            parts._replace(netloc="www.zhihu.com").geturl()
                            if parts.hostname == "zhihu.com"
                            else redirect
                        )
                        continue
                    if status != 200:
                        logger.warning("知乎访问失败，HTTP %d", status)
                        return None
                    return await run_worker(self._parse_page, target, body, workers=self._workers)
                logger.warning("知乎重定向次数过多")
        except (ImportError, OSError, ValueError) as exc:
            logger.warning("知乎抓取失败，异常类型 %s", type(exc).__name__)
        return None

    async def _request(self, url: str) -> tuple[int, str, bytes]:
        if self._session is None:
            CurlOpt, requests = await run_worker(_curl_imports, workers=self._workers)
            if self._closed:
                raise OSError("知乎会话已关闭")
            if self._session is None:
                self._session = requests.AsyncSession(
                    trust_env=False,
                    discard_cookies=True,
                    max_clients=4,
                    impersonate="chrome",
                    curl_options={CurlOpt.PROXY: self._proxy, CurlOpt.NOPROXY: "" if self._proxy else "*"},
                )
        from curl_cffi.curl import CURL_WRITEFUNC_ERROR

        data = bytearray()

        def append(chunk: bytes) -> int:
            # curl 在解压后调用此回调，超限直接中断传输，不保留无界的流式响应队列。
            if len(data) + len(chunk) > _MAX_ZHIHU_BYTES:
                return CURL_WRITEFUNC_ERROR
            data.extend(chunk)
            return len(chunk)

        response = await self._session.get(
            url,
            headers={"Cookie": self._cookies},
            timeout=self._timeout,
            allow_redirects=False,
            content_callback=append,
        )
        return response.status_code, response.headers.get("location", ""), bytes(data)

    def _parse_page(self, target: _Target, body: bytes) -> str | None:
        prefix = body[:16384].decode("utf-8", errors="replace").lower()
        if any(
            marker in prefix
            for marker in (
                'id="zh-zse-ck"',
                "static.zhihu.com/zse-ck/",
                'appname":"zse_ck"',
                "<title>知乎 - 有问题，就会有答案</title>",
            )
        ):
            logger.warning("知乎返回登录或验证页面")
            return None
        data = self._extract_initial_data(body)
        if not data:
            return None
        return self._extract_content(target, data["initialState"])

    @staticmethod
    def _extract_initial_data(text: str | bytes) -> dict | None:
        # 直接在响应字节中定位脚本，只解码 JSON；同时兼容独立调用传入的文本。
        if isinstance(text, str):
            marker, begin, end_tag, pattern = 'id="js-initialData"', "<script", "</script>", _SCRIPT
        else:
            marker, begin, end_tag, pattern = b'id="js-initialData"', b"<script", b"</script>", _SCRIPT_BYTES
        index = text.find(marker)
        start = text.rfind(begin, max(0, index - 1024), index) if index >= 0 else -1
        match = pattern.match(text, start) if start >= 0 else None
        if not match:
            match = pattern.search(text)
        if not match:
            return None
        end = text.find(end_tag, match.end())
        if end < 0:
            return None
        try:
            payload = json.loads(text[match.end() : end])
        except (ValueError, RecursionError):
            return None
        return payload if isinstance(payload, dict) and isinstance(payload.get("initialState"), dict) else None

    def _extract_content(self, target: _Target, state: dict) -> str | None:
        entities = _object(state.get("entities"))
        entity_id = target.entity_id
        if target.kind == "article":
            article = _object(_object(entities.get("articles")).get(entity_id))
            content = extract_fragment(_text(article.get("content")), self._max_length)
            return self._join(_text(article.get("title")), content) if content else None

        question = _object(_object(entities.get("questions")).get(entity_id))
        title = _text(question.get("title"))
        answers = _object(entities.get("answers"))

        def answer_text(answer_id: str) -> str:
            answer = _object(answers.get(answer_id))
            return extract_fragment(_text(answer.get("content")), self._max_length)

        if target.answer_id:
            content = answer_text(target.answer_id)
            return self._join(title, content) if content else None

        detail = extract_fragment(_text(question.get("detail")), self._max_length)
        if detail and len(summary := self._join(title, detail)) >= self._max_length:
            return summary
        by_question = _object(_object(state.get("question")).get("answers"))
        ids = _object(by_question.get(entity_id)).get("ids")
        content = ""
        if isinstance(ids, list):
            for entry in ids:
                key = entry.get("target") if isinstance(entry, dict) else entry
                if isinstance(key, (str, int)) and (content := answer_text(str(key))):
                    break
        return self._join(title, detail, content) if detail or content else None

    def _join(self, *parts: str) -> str:
        joined = "\n\n".join(part for part in parts if part)
        return joined[: self._max_length]
