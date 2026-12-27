"""Yandex Images。上传图片取得 cbirId，再读取精确匹配页面。"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

import aiohttp

from ...core.http import session_scope
from ...core.workers import run_worker
from .base import (
    ReverseImageMatch,
    ReverseImageOutput,
    deduplicate_matches,
    detect_image_mime_and_ext,
    extract_domain,
    is_yandex_internal_url,
    json_attributes,
    normalize_match_url,
)
from .http_base import ChallengeError, HttpReverseImageEngine, ProviderError

_YANDEX_SEARCH_URL = "https://yandex.com/images/search"
_UPLOAD_REQUEST_SPEC = json.dumps({"blocks": [{"block": "b-page_type_search-by-image__link"}]})

# 过滤 Yandex 常见的低质成人/SEO 采集垃圾站（保留正常图站与社区）
_SPAM_KEYWORDS = (
    "fappening",
    "hentai.services",
    "pornhub",
    "xvideos",
    "xnxx",
    "chaturbate",
    "onlyfans leak",
    "刺激影片",
)
# 典型垃圾采集站特征：连续 3 组以上“单汉字+空格+单汉字”
_SPACED_CJK_SPAM_RE = re.compile(r"(?:[\u4e00-\u9fff]\s+){3,}[\u4e00-\u9fff]")


def _is_low_quality_spam(title: str, domain: str, url: str) -> bool:
    combined = f"{title} {domain} {url}".lower()
    if any(kw in combined for kw in _SPAM_KEYWORDS):
        return True
    return bool(_SPACED_CJK_SPAM_RE.search(title))


class YandexVisualEngine(HttpReverseImageEngine):
    engine = "yandex"
    label = "Yandex"
    referer = "https://yandex.com/images/"

    @staticmethod
    def _is_captcha_response(final_url: str, html_text: str) -> bool:
        low_url = (final_url or "").lower()
        if "showcaptcha" in low_url or "/captcha" in low_url:
            return True
        low_html = (html_text or "")[:12000].lower()
        return any(word in low_html for word in ("smartcaptcha", "are you not a robot", "вы не робот"))

    @staticmethod
    def _parse_upload_payload(payload: Any) -> tuple[str, str]:
        """从 Yandex JSON 上传响应中提取 (cbir_id, original_image_url)。"""
        if not isinstance(payload, dict):
            return "", ""
        for block in payload.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            params = block.get("params")
            if not isinstance(params, dict):
                continue
            cbir_id = str(params.get("cbirId") or "").strip()
            orig_url = str(params.get("originalImageUrl") or "").strip()
            if cbir_id or orig_url:
                return cbir_id, orig_url
        return "", ""

    @staticmethod
    def parse_sites_html(html_text: str, max_results: int = 8) -> tuple[list[ReverseImageMatch], list[str]]:
        """解析 Yandex cbir_page=sites 页面中的结构化 data-state JSON。"""
        matches: list[ReverseImageMatch] = []
        similar: list[ReverseImageMatch] = []
        tags: list[str] = []
        seen: set[str] = set()
        fields = ("cbirSites", "cbirTags", "cbirSimilar")

        for state in json_attributes(html_text, "data-state", fields):
            initial = state.get("initialState")
            if not isinstance(initial, dict):
                continue
            sites = initial.get("cbirSites")
            if isinstance(sites, dict) and len(matches) < max_results:
                for site in sites.get("sites") or []:
                    if not isinstance(site, dict):
                        continue
                    url = normalize_match_url(str(site.get("url") or ""))
                    if not url or url in seen or is_yandex_internal_url(url):
                        continue
                    title = str(site.get("title") or "")
                    domain = str(site.get("domain") or "").strip() or extract_domain(url)
                    if _is_low_quality_spam(title, domain, url):
                        continue
                    seen.add(url)
                    matches.append(ReverseImageMatch(title, url, domain, str(site.get("description") or "")))
                    if len(matches) >= max_results:
                        break

            labels = initial.get("cbirTags")
            if isinstance(labels, dict) and len(tags) < 8:
                for label in labels.get("tags") or []:
                    if not isinstance(label, dict):
                        continue
                    text = str(label.get("text") or "").strip()
                    if text and text not in tags:
                        tags.append(text)
                        if len(tags) == 8:
                            break

            if len(matches) >= max_results and len(tags) >= 8:
                break
            # 相似图片可能先于精确匹配出现，只有整页都没有精确匹配时才使用。
            alternatives = initial.get("cbirSimilar")
            if not matches and isinstance(alternatives, dict) and len(similar) < max_results:
                for thumb in alternatives.get("thumbs") or []:
                    if not isinstance(thumb, dict):
                        continue
                    try:
                        query = parse_qs(urlparse(str(thumb.get("linkUrl") or "")).query)
                    except ValueError:
                        continue
                    url = normalize_match_url((query.get("img_url") or [""])[0])
                    if not url or is_yandex_internal_url(url):
                        continue
                    title = str(thumb.get("title") or "")
                    domain = extract_domain(url)
                    if not _is_low_quality_spam(title, domain, url):
                        similar.append(ReverseImageMatch(title, url, domain))
                    if len(similar) >= max_results:
                        break
        return deduplicate_matches(matches or similar, max_results), tags

    async def _upload_image(self, session: aiohttp.ClientSession, data: bytes) -> tuple[str, str]:
        mime, ext = detect_image_mime_and_ext(data)
        form = aiohttp.FormData()
        form.add_field("upfile", data, filename=f"image.{ext}", content_type=mime)
        response = await self.request(
            session, _YANDEX_SEARCH_URL, form=form, max_bytes=256 * 1024,
            params={"rpt": "imageview", "format": "json", "request": _UPLOAD_REQUEST_SPEC},
        )
        if self._is_captcha_response(response.redirect, response.body[:12000].decode("utf-8", errors="ignore")):
            raise ChallengeError("需要完成人机验证")
        if response.redirect:
            raise ProviderError("上传时服务返回了意外的跳转")
        try:
            return self._parse_upload_payload(json.loads(response.body))
        except (ValueError, RecursionError):
            raise ProviderError("无法读取上传结果") from None

    @classmethod
    def _parse_results(cls, data: bytes, max_results: int) -> ReverseImageOutput:
        html = data.decode("utf-8", errors="replace")
        if cls._is_captcha_response("", html):
            raise ChallengeError("需要完成人机验证")
        matches, tags = cls.parse_sites_html(html, max_results)
        return ReverseImageOutput(engine=cls.engine, matches=matches, tags=tags)

    async def _search(self, image_bytes: bytes | None, image_url: str, max_results: int) -> ReverseImageOutput:
        async with session_scope(self._transport) as session:
            params = {"rpt": "imageview", "cbir_page": "sites"}
            if image_bytes:
                cbir_id, image_url = await self._upload_image(session, image_bytes)
                if cbir_id:
                    params["cbir_id"] = cbir_id
                elif not image_url:
                    raise ProviderError("上传结果中缺少图片标识")
            if "cbir_id" not in params:
                params["url"] = image_url
            response = await self.request(session, _YANDEX_SEARCH_URL, params=params)
        if response.redirect:
            raise ProviderError("未获得对应的识图结果页")
        return await run_worker(self._parse_results, response.body, max_results, workers=self._workers)
