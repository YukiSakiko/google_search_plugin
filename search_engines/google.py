"""按地区选择 Google 搜索站点，并在单次 DOM 解析中识别结果和不透明跳转。"""

from __future__ import annotations

import asyncio
import logging
import time
from itertools import islice
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

from lxml import etree
from lxml.html import HtmlElement

from ..core.google_common import GOOGLE_INTERNAL_HOSTS, GOOGLE_SEARCH_DOMAINS, normalize_google_language
from ..core.html import parse_html
from ..core.urls import is_http_url
from .base import SearchResult, tidy_text
from .html_base import HtmlSearchEngine, HtmlStatusError, css_class

logger = logging.getLogger(__name__)
_SUBDOMAIN_BY_LANG = {
    "zh-CN": "www.google.com.hk",
    "zh-Hans": "www.google.com.hk",
    "zh-TW": "www.google.com.tw",
    "zh-Hant": "www.google.com.tw",
    "zh-HK": "www.google.com.hk",
    "ja": "www.google.co.jp",
    "ja-JP": "www.google.co.jp",
    "ko": "www.google.co.kr",
    "ko-KR": "www.google.co.kr",
    "en-GB": "www.google.co.uk",
}
_OPERA_MINI_USER_AGENT = "Opera/9.80 (J2ME/MIDP; Opera Mini/8.0.35626/191.249; U; en) Presto/2.12.423 Version/12.16"
_SNIPPET = etree.XPath(
    f"(.//div[({css_class('ilUpNd')} and {css_class('H66NU')}) or {css_class('VwiC3b')} or {css_class('IsZvec')} or @data-sncf]"
    f" | .//span[{css_class('aCOpRe')}])[1]"
)
_REDIRECTS = etree.XPath("//a[contains(@href, '/url?')]/@href")


class GoogleEngine(HtmlSearchEngine):
    _hosts = frozenset(f"www.{host}" for host in GOOGLE_SEARCH_DOMAINS)

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.language = normalize_google_language(self.config.get("language") or "")
        self._domain = _SUBDOMAIN_BY_LANG.get(self.language, "www.google.com")
        self._blocked_until = 0.0

    def _build_url(self, query: str) -> str:
        language = self.language
        if language in {"zh-CN", "zh-Hans"}:
            lr = "zh-CN"
        elif language in {"zh-TW", "zh-HK", "zh-Hant"}:
            lr = "zh-TW"
        else:
            lr = language.split("-")[0]
        params = {
            "q": query,
            "hl": language,
            "lr": f"lang_{lr}",
            "ie": "utf8",
            "oe": "utf8",
            "filter": "0",
            "safe": "off",
            "pws": "0",
            "client": "ms-opera-mini",
        }
        return f"https://{self._domain}/search?{urlencode(params)}"

    def _approved(self, url: str) -> bool:
        return super()._approved(url) and urlsplit(url).path.rstrip("/") == "/search"

    async def _fetch(self, url: str) -> tuple[int, str, str]:
        # client=ms-opera-mini 配套精简版页面，使用固定标识，避免返回需执行脚本的空页面。
        return await self._request_html(
            url,
            headers={
                "User-Agent": _OPERA_MINI_USER_AGENT,
                "Cookie": "CONSENT=YES+",
                "Accept-Language": f"{self.language},{self.language.split('-')[0]};q=0.9",
            },
        )

    @staticmethod
    def _is_captcha(status: int, final_url: str, html: str) -> bool:
        parts = urlsplit(final_url)
        if status in {403, 429} or parts.hostname == "sorry.google.com" or parts.path.startswith("/sorry"):
            return True
        return (
            len(html) < 5000
            and "<h3" not in html
            and any(
                marker in html for marker in ("/sorry/", "g-recaptcha", "recaptcha/enterprise", "solveSimpleChallenge")
            )
        )

    @staticmethod
    def _is_javascript_wall(status: int, html: str) -> bool:
        if status != 200 or len(html) <= 50_000 or "<h3" in html or "/url?q=" in html:
            return False
        sample = (html[:16384] + html[-4096:]).lower()
        return "<noscript" in sample and "window.google" in sample

    @classmethod
    def _clean_url(cls, raw: str) -> str:
        if not raw:
            return ""
        try:
            parts = urlsplit(raw)
            if parts.path == "/url" and (
                not parts.netloc or parts.hostname in cls._hosts or parts.hostname in GOOGLE_SEARCH_DOMAINS
            ):
                params = parse_qs(parts.query, max_num_fields=128)
                return params.get("q", [""])[0] or params.get("url", [""])[0]
        except ValueError:
            return ""
        return "https:" + raw if raw.startswith("//") else raw

    @staticmethod
    def _is_google_internal(url: str) -> bool:
        host = (urlsplit(url).hostname or "").rstrip(".")
        return any(host == domain or host.endswith("." + domain) for domain in GOOGLE_INTERNAL_HOSTS)

    @staticmethod
    def _extract_snippet(anchor: HtmlElement) -> str:
        for parent in islice(anchor.iterancestors("div"), 6):
            # 精简版摘要和标题位于不同的子树。遇到包含多个结果的容器后，不能借用邻居的摘要。
            headings = parent.iterdescendants("h3")
            next(headings, None)
            if next(headings, None) is not None:
                break
            nodes = _SNIPPET(parent)
            if nodes:
                return tidy_text(" ".join(nodes[0].itertext()))
            if "Gx5Zad" in parent.classes:
                break
        return ""

    @classmethod
    def _parse(cls, html: str, limit: int) -> tuple[list[SearchResult], bool]:
        root = parse_html(html)
        if root is None:
            return [], False
        results = []
        seen = set()
        for heading in root.iter("h3"):
            anchor = next(heading.iterancestors("a"), None)
            if anchor is None:
                continue
            title = tidy_text(heading.text_content())
            url = cls._clean_url(anchor.get("href", ""))
            if not title or not is_http_url(url) or url in seen or cls._is_google_internal(url):
                continue
            seen.add(url)
            snippet = cls._extract_snippet(anchor)
            results.append(SearchResult(title, url, snippet, snippet, len(results)))
            if len(results) >= limit:
                break
        if results:
            return results, False
        # 只有实际外链变成令牌时才重试，查询词中包含 uoh=3 或 q=CAES 不算。
        for href in _REDIRECTS(root):
            target = cls._clean_url(href)
            if target.startswith("CAES") or (target and not is_http_url(target) and "uoh=3" in href):
                return [], True
        return [], False

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = query.strip()
        if not query or time.monotonic() < self._blocked_until:
            return []
        limit = num_results if num_results > 0 else self.max_results
        url = self._build_url(query)
        try:
            async with asyncio.timeout(self.TIMEOUT):
                for _ in range(2):
                    status, final_url, html = await self._fetch(url)
                    if self._is_captcha(status, final_url, html):
                        self._blocked_until = time.monotonic() + 300
                        logger.warning("Google 搜索暂时需要验证，稍后再试")
                        return []
                    if status != 200:
                        raise HtmlStatusError(status)
                    if self._is_javascript_wall(status, html):
                        self._blocked_until = time.monotonic() + 60
                        return []
                    results, opaque = await self._parse_in_worker(self._parse, html, limit)
                    del html
                    if not opaque:
                        return results
        except (OSError, ValueError) as exc:
            if self.config.get("_raise_api_errors"):
                raise
            logger.info("Google 搜索失败，异常类型 %s", type(exc).__name__)
        return []
