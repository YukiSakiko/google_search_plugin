"""Bing 网页、图片搜索及跳转地址解析。"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import re
import time
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

from lxml import etree

from ..core.html import parse_html
from ..core.urls import normalize_url
from .base import SearchResult, tidy_text
from .html_base import HtmlSearchEngine, HtmlStatusError, css_class, image_url

logger = logging.getLogger(__name__)
_ENGLISH_WORDS = (
    "a an the and or but if of in on at to for from by with is are was were be been being has have had do does did "
    "will would can could should shall may might must this that these those it its as we you they he she"
)
_CHINESE_WORDS = "的 了 是 在 我 你 他 她 它 和 与 或 但 如果 怎样 怎么 如何 什么 为什么 为何 是否 应该 可以 能否 哪个 哪些 哪里 这个 那个"
_STOPWORDS_EN = frozenset(_ENGLISH_WORDS.split())
_STOPWORDS_ZH = frozenset(_CHINESE_WORDS.split())
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_CARDS = etree.XPath(f"//*[{css_class('b_algo')}]")
_TITLE = etree.XPath("(.//h2//a[@href] | .//h3//a[@href])[1]")
_CAPTION = etree.XPath(f"(.//*[{css_class('b_caption')}]//p)[1]")
_OTHER_TEXT = etree.XPath(
    f"(.//*[{css_class('b_caption')} or {css_class('b_descript')} or {css_class('b_snippet')}])[1]"
)
_ICONS = etree.XPath(f".//span[{css_class('algoSlug_icon')}]")
_IMAGES = etree.XPath(f"//a[{css_class('iusc')}]")


class BingEngine(HtmlSearchEngine):
    _hosts = frozenset({"cn.bing.com", "www.bing.com"})
    base_urls = ("https://cn.bing.com", "https://www.bing.com")

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.region = self.config.get("region", "zh-CN")
        self._cooldowns: dict[tuple[str, str], float] = {}

    @staticmethod
    def _decode_bing_redirect(raw: str) -> str:
        if not isinstance(raw, str):
            return ""
        url = normalize_url(raw, "https://www.bing.com" if raw.startswith(("/ck/a?", "//")) else "")
        if not url:
            return ""
        parts = urlsplit(url)
        host = parts.hostname or ""
        if not (host == "bing.com" or host.endswith(".bing.com")) or parts.path.rstrip("/") != "/ck/a":
            return url
        # 只解析最外层查询串，不能提前把目标中的 %26 或 %23 还原成分隔符。
        try:
            target = parse_qs(parts.query, max_num_fields=128).get("u", [""])[0]
        except ValueError:
            return ""
        if target.startswith("a1"):
            token = target[2:]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+={0,2}", token):
                return ""
            try:
                target = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
            except (binascii.Error, UnicodeError):
                return ""
        return normalize_url(target)

    @staticmethod
    def _build_keywords(query: str) -> list[str]:
        keywords = []
        for segment in re.findall(r"[a-z0-9+#]+|[\u3400-\u9fff]+", query[:4096].lower()):
            if segment.isascii():
                if segment not in _STOPWORDS_EN and len(segment) > 1:
                    keywords.append(segment)
            elif len(segment) <= 4:
                if segment not in _STOPWORDS_ZH:
                    keywords.append(segment)
            else:
                for idx in range(len(segment) - 1):
                    pair = segment[idx : idx + 2]
                    if pair not in _STOPWORDS_ZH:
                        keywords.append(pair)
        return list(dict.fromkeys(keywords))

    async def _get_next_page(self, query: str, *, base_url: str, market: str) -> str:
        params = {"q": query, "adlt": "off"}
        headers = {}
        if market:
            params["mkt"] = market
            headers["Accept-Language"] = f"{market},{market.split('-')[0]};q=0.9" if "-" in market else market
        return await self._get_html(f"{base_url}/search?{urlencode(params)}", headers=headers)

    @classmethod
    def _parse_page_results(cls, html: str, keywords: list[str], limit: int) -> list[SearchResult]:
        root = parse_html(html)
        if root is None:
            return []
        results = []
        seen = set()
        for idx, card in enumerate(_CARDS(root)):
            anchors = _TITLE(card)
            if not anchors:
                continue
            title = tidy_text(anchors[0].text_content())
            url = cls._decode_bing_redirect(anchors[0].get("href"))
            if not title or not url or url in seen:
                continue
            nodes = _CAPTION(card) or _OTHER_TEXT(card)
            snippet = ""
            if nodes:
                for icon in _ICONS(nodes[0]):
                    icon.drop_tree()
                snippet = tidy_text(nodes[0].text_content())
            visible = f"{title} {snippet}".lower()
            if keywords and not any(keyword in visible for keyword in keywords):
                continue
            seen.add(url)
            results.append(SearchResult(title, url, snippet, snippet, idx))
            if len(results) >= limit:
                break
        return results

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = query.strip()
        if not query:
            return []
        keywords = self._build_keywords(query)
        limit = num_results if num_results > 0 else self.max_results
        cn, www = self.base_urls
        variants = [(cn, self.region), (www, self.region), (www, "")] if _CJK.search(query) else [(www, "")]
        failure = None
        try:
            async with asyncio.timeout(self.TIMEOUT):
                for base, market in dict.fromkeys(variants):
                    if self._cooldowns.get((base, market), 0) > time.monotonic():
                        continue
                    try:
                        html = await self._get_next_page(query, base_url=base, market=market)
                        failure = None
                        if "b_algo" not in html:
                            self._cooldowns[base, market] = time.monotonic() + 30
                            del html
                            continue
                        results = await self._parse_in_worker(self._parse_page_results, html, keywords, limit)
                        del html
                        if results:
                            return results
                    except (ValueError, OSError) as exc:
                        if isinstance(exc, HtmlStatusError) and exc.status in {403, 429}:
                            self._cooldowns[base, market] = time.monotonic() + 60
                        logger.info("Bing 搜索区域请求失败，异常类型 %s", type(exc).__name__)
                        failure = type(exc).__name__
        except TimeoutError:
            failure = "TimeoutError"
        if failure and self.config.get("_raise_api_errors"):
            raise OSError(f"Bing 搜索失败 ({failure})")
        return []

    @staticmethod
    def _parse_images(html: str, base: str, query: str, limit: int) -> list[dict[str, str]]:
        root = parse_html(html)
        if root is None:
            return []
        results = []
        seen = set()
        for elem in _IMAGES(root):
            try:
                raw = json.loads(elem.get("m", "{}"))
            except (ValueError, RecursionError):
                raw = {}
            meta = raw if isinstance(raw, dict) else {}
            image = image_url(meta.get("murl"), base)
            title = tidy_text(meta.get("t"))
            if not image and (node := elem.find(".//img")) is not None:
                image = image_url(node.get("data-src") or node.get("src"), base)
                title = tidy_text(node.get("alt"))
            if image and image not in seen:
                seen.add(image)
                thumb = image_url(meta.get("turl"), base) or image
                results.append({"image": image, "title": title or query, "thumbnail": thumb})
                if len(results) >= limit:
                    break
        return results

    async def search_images(self, query: str, num_results: int) -> list[dict[str, str]]:
        if not query.strip():
            return []
        limit = min(num_results if num_results > 0 else self.max_results, 150)
        params = urlencode({"q": query, "first": 1, "count": limit, "cw": 1177, "ch": 826, "FORM": "HDRSC2"})
        try:
            async with asyncio.timeout(self.TIMEOUT):
                for base in self.base_urls:
                    try:
                        html = await self._get_html(f"{base}/images/search?{params}")
                        results = await self._parse_in_worker(self._parse_images, html, base, query, limit)
                        del html
                        if results:
                            return results
                    except (OSError, ValueError) as exc:
                        logger.info("Bing 图片搜索失败，异常类型 %s", type(exc).__name__)
        except TimeoutError:
            logger.info("Bing 图片搜索超时")
        return []
