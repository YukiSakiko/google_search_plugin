"""搜狗网页、跳转和图片结果。"""

from __future__ import annotations

from html import unescape
from urllib.parse import urlencode, urlsplit
import asyncio
import json
import logging
import re
import time

from lxml import etree

from ..core.html import parse_html
from ..core.urls import normalize_url, parse_http_url
from .base import SearchResult, image_candidate_limit, tidy_text
from .html_base import HtmlSearchEngine, HtmlStatusError, css_class, image_url, result_section
from .registry import EngineInput

logger = logging.getLogger(__name__)
_BASE = "https://www.sogou.com"
_LINK_HOSTS = frozenset({"sogou.com", "www.sogou.com", "m.sogou.com"})
_REDIRECT_TIMEOUT = 3.0
_CONTAINER = re.compile(r"""<div\s+class=['"](?:vrwrap|rb)(?:\s|['"])""")
_EARLY_RESULT = re.compile(r"\b(?:vrwrap|rb)\b")
_CARDS = etree.XPath(f"//div[@class][{css_class('vrwrap')} or {css_class('rb')}]")
_TITLE = etree.XPath("(.//h3//a[@href])[1]")
_SNIPPET = etree.XPath(f"(.//div[{css_class('fz-mid')} and {css_class('p')}] | .//*[{css_class('txt-box')}]//p)[1]")
_IMAGES = etree.XPath(f"//*[{css_class('img-box')} or {css_class('pic-box')} or {css_class('pic')}]//img")
_SOGOU_REDIRECT_RE = re.compile(
    r"""(?:window\.)?location(?:\.replace\s*\(|\.href\s*=|\s*=)\s*(['"])([^'"\r\n]{1,8192})\1""",
    re.IGNORECASE,
)


class SogouEngine(HtmlSearchEngine):
    IMAGE_BASE_URL = "https://pic.sogou.com"
    _hosts = _LINK_HOSTS | {"pic.sogou.com"}

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.headers["Accept-Language"] = "zh-CN,zh;q=0.9,en;q=0.8"
        self._redirect_slots = asyncio.Semaphore(6)
        self._blocked_until = 0.0

    async def _get_next_page(self, query: str) -> str:
        params = {
            "query": query,
            "ie": "utf8",
            "from": self.config.get("s_from", "input"),
            "sst_type": self.config.get("sst_type", "normal"),
        }
        status, location, html = await self._request_html(f"{_BASE}/web?{urlencode(params)}", follow=False)
        if status in {403, 429} or urlsplit(location).path.startswith("/captcha"):
            self._blocked_until = time.monotonic() + 120
            return ""
        if status != 200:
            raise HtmlStatusError(status)
        return html

    @staticmethod
    def _parse_page_results(html: str, limit: int) -> tuple[list[SearchResult], list[tuple[SearchResult, str]]]:
        root = parse_html(result_section(html, _CONTAINER, _EARLY_RESULT))
        if root is None:
            return [], []
        results = []
        redirects = []
        seen = set()
        for card in _CARDS(root):
            anchors = _TITLE(card)
            if not anchors:
                continue
            href = anchors[0].get("href", "")
            parsed = parse_http_url(href, _BASE if href.startswith("/") else "")
            title = tidy_text(anchors[0].text_content())
            if not title or not parsed or parsed.url in seen:
                continue
            nodes = _SNIPPET(card)
            snippet = tidy_text(nodes[0].text_content()) if nodes else ""
            result = SearchResult(title, parsed.url, snippet, snippet, len(results))
            results.append(result)
            seen.add(parsed.url)
            parts = parsed.parts
            if parts.path == "/link" and parts.query and parts.hostname in _LINK_HOSTS:
                redirects.append((result, parts._replace(scheme="https").geturl()))
            if len(results) >= limit:
                break
        return results, redirects

    async def _parse_sogou_redirect(self, url: str) -> str:
        # 只读取搜狗跳转页。外部目标交由正文抓取器在公网检查后访问。
        status, location, html = await self._request_html(url, follow=False, max_bytes=128 * 1024)
        if status in {301, 302, 303, 307, 308}:
            return location if location and not urlsplit(location).path.startswith("/captcha") else url
        match = _SOGOU_REDIRECT_RE.search(html)
        if not match:
            return url
        target = unescape(match[2].replace(r"\/", "/"))
        return normalize_url(target, url if target.startswith("/") else "") or url

    async def _resolve(self, row: SearchResult, url: str) -> None:
        try:
            async with self._redirect_slots:
                row.url = await self._parse_sogou_redirect(url)
        except (ValueError, OSError) as exc:
            # 原始搜狗地址仍可在浏览器中打开，单个站点超时不应丢掉整页结果。
            logger.debug("搜狗跳转解析失败，异常类型 %s", type(exc).__name__)

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        if not query.strip() or time.monotonic() < self._blocked_until:
            return []
        limit = self._limit(num_results)
        results = []
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.TIMEOUT
        try:
            async with asyncio.timeout_at(deadline):
                html = await self._get_next_page(query.strip())
                results, redirects = await self._parse_in_worker(self._parse_page_results, html, limit)
                del html
                # 跳转解析是可选步骤。提前结束，避免引擎链到期时连同已取得的结果一起取消。
                remaining = deadline - loop.time()
                if redirects and remaining > 0:
                    async with asyncio.timeout(min(_REDIRECT_TIMEOUT, remaining / 2)):
                        await asyncio.gather(*(self._resolve(row, url) for row, url in redirects))
        except (OSError, ValueError) as exc:
            if not results and self.config.get("_raise_api_errors"):
                raise
            logger.info("搜狗搜索未完全成功，异常类型 %s", type(exc).__name__)
        unique = {}
        for result in results:
            if result.url not in unique:
                result.rank = len(unique)
                unique[result.url] = result
        return list(unique.values())

    @classmethod
    def _parse_images(cls, raw: str, query: str, limit: int) -> list[dict[str, str]]:
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            root = parse_html(raw)
            if root is None:
                return []
            items = (
                {"pic_url": img.get("data-src") or img.get("src"), "title": img.get("alt")} for img in _IMAGES(root)
            )
        else:
            if not isinstance(data, dict) or not data.get("success") or not isinstance(data.get("items"), list):
                return []
            items = data["items"]
        results = []
        seen = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            image = image_url(item.get("pic_url") or item.get("picUrl"), cls.IMAGE_BASE_URL)
            if not image or image in seen:
                continue
            seen.add(image)
            thumb = image_url(item.get("thumb_url") or item.get("thumbUrl"), cls.IMAGE_BASE_URL)
            title = tidy_text(item.get("title") or item.get("name"))
            results.append({"image": image, "title": title or query, "thumbnail": thumb or image})
            if len(results) >= limit:
                break
        return results

    async def search_images(self, query: str, num_results: int) -> list[dict[str, str]]:
        if not query.strip():
            return []
        params = urlencode(
            {"query": query.strip(), "mode": 1, "start": 0, "reqType": "ajax", "reqFrom": "result", "tn": 0}
        )
        limit = image_candidate_limit(self.max_results, num_results)
        try:
            async with asyncio.timeout(self.TIMEOUT):
                body = await self._get_html(f"{self.IMAGE_BASE_URL}/pics?{params}")
                return await self._parse_in_worker(self._parse_images, body, query, limit)
        except (OSError, ValueError) as exc:
            logger.info("搜狗图片搜索失败，异常类型 %s", type(exc).__name__)
            return []
