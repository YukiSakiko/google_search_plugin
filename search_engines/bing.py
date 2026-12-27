"""Bing 网页、图片搜索及跳转地址解析。"""

from __future__ import annotations

from collections.abc import Iterator
from html import unescape
from typing import Any
from urllib.parse import urlencode
import asyncio
import json
import logging
import re
import time

from lxml import etree

from ..core.html import parse_html
from ..core.urls import decode_bing_redirect
from .base import SearchResult, image_candidate_limit, tidy_text
from .html_base import (
    RAW_TAG_INITIALS,
    RAW_TAG_NAMES,
    HtmlSearchEngine,
    HtmlStatusError,
    css_class,
    image_url,
    result_section,
)
from .registry import EngineInput

logger = logging.getLogger(__name__)
_ENGLISH_WORDS = (
    "a an the and or but if of in on at to for from by with is are was were be been being has have had do does did "
    "will would can could should shall may might must this that these those it its as we you they he she"
)
_CHINESE_WORDS = "的 了 是 在 我 你 他 她 它 和 与 或 但 如果 怎样 怎么 如何 什么 为什么 为何 是否 应该 可以 能否 哪个 哪些 哪里 这个 那个"
_STOPWORDS_EN = frozenset(_ENGLISH_WORDS.split())
_STOPWORDS_ZH = frozenset(_CHINESE_WORDS.split())
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_CONTAINER = re.compile(r"""<ol\s+id=['"]b_results['"]|<(?:li|div)\s+class=['"]b_algo(?:\s|['"])""")
_CARDS = etree.XPath(f"//*[@class][{css_class('b_algo')}]")
_TITLE = etree.XPath("(.//h2//a[@href] | .//h3//a[@href])[1]")
_CAPTION = etree.XPath(f"(.//*[{css_class('b_caption')}]//p)[1]")
_OTHER_TEXT = etree.XPath(
    f"(.//*[{css_class('b_caption')} or {css_class('b_descript')} or {css_class('b_snippet')}])[1]"
)
_ICONS = etree.XPath(f".//span[{css_class('algoSlug_icon')}]")
_IMAGES = etree.XPath(f"//a[{css_class('iusc')}]")
_IMAGE_TAG = re.compile(
    rf"<(?=[!{RAW_TAG_INITIALS}]|a\s)(?:!--.*?(?:-->|\Z)|(?P<raw>{RAW_TAG_NAMES})\b.*?(?:</(?P=raw)\s*>|\Z)"
    r"""|a(?P<attrs>\s(?:[^"'<>]++|"[^"]*"|'[^']*')*+)>)""",
    re.IGNORECASE | re.DOTALL | re.ASCII,
)
_ATTRIBUTE = re.compile(r"""\s([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>]+))""")


def _image_metadata(html: str) -> Iterator[str]:
    """只扫描锚点的属性，跳过注释和脚本里的同名字符串。"""
    for match in _IMAGE_TAG.finditer(html):
        attrs = match["attrs"]
        if not attrs or "iusc" not in attrs:
            continue
        if html.rfind("<", 0, match.start()) > html.rfind(">", 0, match.start()):
            continue
        fields = {m[1].lower(): m[2] or m[3] or m[4] or "" for m in _ATTRIBUTE.finditer(attrs)}
        if "iusc" in fields.get("class", "").split():
            # 常见卡片只转义 JSON 双引号，含其他实体时仍按 HTML 规则解码一次。
            value = fields.get("m", "").replace("&quot;", '"')
            yield unescape(value) if "&" in value else value


def _image_info(value: str) -> dict[str, Any]:
    try:
        meta = json.loads(value)
    except (ValueError, RecursionError):
        return {}
    return meta if isinstance(meta, dict) else {}


class BingEngine(HtmlSearchEngine):
    _hosts = frozenset({"cn.bing.com", "www.bing.com"})
    base_urls = ("https://cn.bing.com", "https://www.bing.com")

    def __init__(self, config: EngineInput | None = None) -> None:
        super().__init__(config)
        self.region = self.config.get("region", "zh-CN")
        self._cooldowns: dict[tuple[str, str], float] = {}
        self._cn_empty_responses = 0
        self._cn_demoted_until = 0.0

    _decode_bing_redirect = staticmethod(decode_bing_redirect)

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
        root = parse_html(result_section(html, _CONTAINER, "b_algo"))
        if root is None:
            return []
        results = []
        seen = set()
        for card in _CARDS(root):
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
            results.append(SearchResult(title, url, snippet, snippet, len(results)))
            if len(results) >= limit:
                break
        return results

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        query = query.strip()
        if not query:
            return []
        keywords = self._build_keywords(query)
        limit = self._limit(num_results)
        cn, www = self.base_urls
        variants = [(www, "")]
        if _CJK.search(query):
            # 国内节点连续返回空壳时仍可作为最后一个备选，避免丢失只在该区域可用的结果。
            variants = [(cn, self.region), (www, self.region), (www, "")]
            if time.monotonic() < self._cn_demoted_until:
                variants.append(variants.pop(0))
        available = [pair for pair in dict.fromkeys(variants) if self._cooldowns.get(pair, 0) <= time.monotonic()]
        failure = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.TIMEOUT
        try:
            async with asyncio.timeout_at(deadline):
                for index, (base, market) in enumerate(available):
                    try:
                        # 节点挂起时给同一搜索的剩余变体留出请求时间。
                        async with asyncio.timeout((deadline - loop.time()) / (len(available) - index)):
                            html = await self._get_next_page(query, base_url=base, market=market)
                        failure = None
                        empty = "b_algo" not in html
                        if base == cn:
                            self._cn_empty_responses = self._cn_empty_responses + 1 if empty else 0
                            if self._cn_empty_responses >= 2:
                                self._cn_demoted_until = time.monotonic() + 600
                                self._cn_empty_responses = 0
                            elif not empty:
                                self._cn_demoted_until = 0
                        if empty:
                            self._cooldowns[base, market] = time.monotonic() + 30
                            del html
                            continue
                        try:
                            results = await self._parse_in_worker(self._parse_page_results, html, keywords, limit)
                        finally:
                            del html
                        if results:
                            return results
                    except (ValueError, OSError) as exc:
                        if base == cn:
                            self._cn_empty_responses = 0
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
        if "iusc" not in html:
            return []
        results = []
        seen = set()
        for value in _image_metadata(html):
            meta = _image_info(value)
            image = image_url(meta.get("murl"), base)
            if not image:
                # 老页面把图片放在内部 img 标签里，按原始顺序从 DOM 重新读取。
                break
            if image in seen:
                continue
            seen.add(image)
            raw_thumb = meta.get("turl")
            thumb = image if raw_thumb == meta.get("murl") else image_url(raw_thumb, base) or image
            results.append({"image": image, "title": tidy_text(meta.get("t")) or query, "thumbnail": thumb})
            if len(results) >= limit:
                return results
        else:
            return results

        root = parse_html(html)
        if root is None:
            return []
        results = []
        seen = set()
        for elem in _IMAGES(root):
            meta = _image_info(elem.get("m", "{}"))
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
        limit = image_candidate_limit(self.max_results, num_results)
        params = urlencode({"q": query, "first": 1, "count": limit, "cw": 1177, "ch": 826, "FORM": "HDRSC2"})
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.TIMEOUT
        try:
            async with asyncio.timeout_at(deadline):
                for index, base in enumerate(self.base_urls):
                    try:
                        async with asyncio.timeout((deadline - loop.time()) / (len(self.base_urls) - index)):
                            html = await self._get_html(f"{base}/images/search?{params}")
                        try:
                            results = await self._parse_in_worker(self._parse_images, html, base, query, limit)
                        finally:
                            del html
                        if results:
                            return results
                    except (OSError, ValueError) as exc:
                        logger.info("Bing 图片搜索失败，异常类型 %s", type(exc).__name__)
        except TimeoutError:
            logger.info("Bing 图片搜索超时")
        return []
