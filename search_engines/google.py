"""按地区选择 Google 搜索站点，并在单次 DOM 解析中识别结果和不透明跳转。"""

from __future__ import annotations

from itertools import islice
from urllib.parse import SplitResult, parse_qs, urlencode, urlsplit
import asyncio
import logging
import re
import time

from lxml import etree
from lxml.html import HtmlElement

from ..core.google_common import GOOGLE_INTERNAL_HOSTS, GOOGLE_SEARCH_DOMAINS, normalize_google_language
from ..core.html import parse_html
from ..core.urls import ParsedUrl, parse_http_url
from .base import SearchResult, tidy_text
from .html_base import HtmlSearchEngine, HtmlStatusError, css_class, result_section
from .registry import EngineInput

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
_REDIRECTS = etree.XPath("//a[contains(@href, '/url?') and not(.//h3)]/@href")
_CONTAINER = re.compile(r"""<div\s+class=['"]Gx5Zad(?:\s|['"])""")
_EARLY_RESULT = re.compile(r"<h3\b|/url\?", re.IGNORECASE)
_INTERNAL_SUFFIXES = tuple(f".{domain}" for domain in GOOGLE_INTERNAL_HOSTS)


class GoogleEngine(HtmlSearchEngine):
    _hosts = frozenset(f"www.{host}" for host in GOOGLE_SEARCH_DOMAINS)

    def __init__(self, config: EngineInput | None = None) -> None:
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

    def _approved(self, parts: SplitResult) -> bool:
        return super()._approved(parts) and parts.path.rstrip("/") == "/search"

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
    def _parse_link(cls, raw: str) -> tuple[ParsedUrl | None, bool]:
        """保留目标查询串，只解析一次跳转外壳及实际外链。"""
        if raw.startswith("/url?"):
            query = raw[5:].partition("#")[0]
        else:
            parsed = parse_http_url("https:" + raw if raw.startswith("//") else raw)
            if not parsed or parsed.parts.path != "/url":
                return parsed, False
            host = parsed.parts.hostname
            if host not in cls._hosts and host not in GOOGLE_SEARCH_DOMAINS:
                return parsed, False
            query = parsed.parts.query
        try:
            params = parse_qs(query, max_num_fields=128)
        except ValueError:
            return None, False
        target = params.get("q", [""])[0] or params.get("url", [""])[0]
        parsed = parse_http_url(target)
        opaque = target.startswith("CAES") or (bool(target) and parsed is None and "3" in params.get("uoh", ()))
        return parsed, opaque

    @classmethod
    def _clean_url(cls, raw: str) -> str:
        parsed, _ = cls._parse_link(raw)
        return parsed.url if parsed else ""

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
        root = parse_html(result_section(html, _CONTAINER, _EARLY_RESULT))
        if root is None:
            return [], False
        results = []
        seen = set()
        opaque = False
        for heading in root.iter("h3"):
            anchor = next(heading.iterancestors("a"), None)
            if anchor is None:
                continue
            parsed, encrypted = cls._parse_link(anchor.get("href", ""))
            opaque |= encrypted
            if not parsed or parsed.url in seen:
                continue
            host = (parsed.parts.hostname or "").rstrip(".")
            if host in GOOGLE_INTERNAL_HOSTS or host.endswith(_INTERNAL_SUFFIXES):
                continue
            title = tidy_text(heading.text_content())
            if not title:
                continue
            url = parsed.url
            seen.add(url)
            snippet = cls._extract_snippet(anchor)
            results.append(SearchResult(title, url, snippet, snippet, len(results)))
            if len(results) >= limit:
                break
        if results:
            return results, False
        # 只有实际外链变成令牌时才重试，查询词中包含 uoh=3 或 q=CAES 不算。
        return [], opaque or any(cls._parse_link(href)[1] for href in _REDIRECTS(root))

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = query.strip()
        if not query or time.monotonic() < self._blocked_until:
            return []
        limit = self._limit(num_results)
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
