"""Bing Visual Search 纯 HTTP 反向以图搜图，支持公网图片 URL 和本地图片。"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlencode, urlsplit
import base64
import re

from lxml import etree

from ...core.html import parse_html
from ...core.http import ResponseTooLarge
from ...core.urls import decode_bing_redirect, normalize_url
from ...core.workers import run_worker
from ..html_base import css_class
from .base import (
    ReverseImageMatch,
    ReverseImageOutput,
    deduplicate_matches,
    is_bing_internal_url,
    json_attributes,
    normalize_match_url,
)
from .http_base import ChallengeError, HttpReverseImageEngine, ProviderError, check_status

if TYPE_CHECKING:
    from curl_cffi.requests import AsyncSession, Cookies

_BING_SBI_URL = "https://www.bing.com/images/search"
_MAX_PAGE_BYTES = 4 * 1024 * 1024
_CHALLENGE = re.compile(r"one last step|verify (?:you are|you're) human|请验证您是人类|验证码", re.IGNORECASE)
_PANELS = etree.XPath(f"//*[@id='mmwebvsi' or {css_class('acfMmWebVsi')}]")
_CARDS = etree.XPath(f".//*[{css_class('iacfmit')}]")
_TITLE = etree.XPath(f"(.//*[{css_class('iacf_tt')}])[1]")
_SOURCE = etree.XPath(f"(.//a[{css_class('iacf_dm')}]/@href | .//*[{css_class('iacf_dm')}]//a/@href)[1]")
_GENERIC_LABELS = {
    "image",
    "image search",
    "visual search",
    "bing visual search",
    "search by image",
    "图片搜索",
    "以图搜图",
}


def _curl_imports():
    from curl_cffi import CurlOpt, requests

    return CurlOpt, requests


def _result_url(current: str, redirect: str) -> str:
    """仅跟随本次上传的图片标识。跳回 /images 的推荐流即使返回 200 也与原图无关。"""
    url = normalize_url(redirect, current)
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc != "www.bing.com":
        raise ProviderError("必应识图跳转地址无效")
    fields = parse_qs(parts.query, keep_blank_values=True, max_num_fields=64)
    key = {"/images/search": "insightsToken", "/search": "bcid"}.get(parts.path)
    ids = fields.get(key, []) if key else []
    if len(ids) != 1 or not ids[0].strip():
        raise ProviderError("必应未返回本次图片的结果页")
    previous = parse_qs(urlsplit(current).query, max_num_fields=64)
    if ("bcid" in previous and key != "bcid") or (key in previous and ids != previous[key]):
        raise ProviderError("必应识图页面已更换")
    return url


def _label(url: str) -> str:
    query = parse_qs(urlsplit(url).query, max_num_fields=64).get("q", [""])[0]
    label = " ".join(query.split())
    if len(label) > 96 or "://" in label or label.lower().startswith("imgurl:") or label.lower() in _GENERIC_LABELS:
        return ""
    return label


class BingVisualEngine(HttpReverseImageEngine):
    engine = "bing"
    label = "必应"
    referer = "https://www.bing.com/visualsearch"
    _client: AsyncSession | None = None

    @staticmethod
    def parse_sbi_html(html_text: str, max_results: int = 8, *, legacy: bool = True) -> list[ReverseImageMatch]:
        """读取识图面板的来源卡片，兼容旧版 SBI 页面 m 属性中的 JSON。"""
        if max_results < 1:
            return []
        root = parse_html(html_text)
        if root is None:
            return []
        if root.xpath('//*[@id="captcha-form" or @id="challenge-form" or @id="b_captcha"]') or any(
            _CHALLENGE.search(text) for text in root.xpath("//title/text() | //h1/text()")
        ):
            raise ChallengeError("必应需要验证")

        matches: list[ReverseImageMatch] = []
        seen: set[str] = set()

        def add(raw: str, title: str, domain: str = "", snippet: str = "") -> None:
            url = normalize_match_url(decode_bing_redirect(raw))
            if not url or url in seen or is_bing_internal_url(url):
                return
            seen.add(url)
            matches.append(ReverseImageMatch(title=title, url=url, source=domain, snippet=snippet))

        panels = _PANELS(root)
        for panel in panels:
            for card in _CARDS(panel):
                links = _SOURCE(card)
                if not links:
                    continue
                heading = _TITLE(card)
                title = "".join(heading[0].itertext()).strip() if heading else ""
                add(links[0], title[:256])
                if len(matches) >= max_results:
                    return deduplicate_matches(matches, max_results)

        # 旧调用方可以直接传入 SBI 卡片片段。线上响应只能读取本次识图面板内的 m 属性。
        if not panels and legacy:
            panels = [root.getroottree().getroot()]
        for scope in panels:
            if len(matches) >= max_results:
                break
            for row in json_attributes(scope, "m", ("purl", "hostPageUrl")):
                add(
                    str(row.get("purl") or row.get("hostPageUrl") or ""),
                    str(row.get("t") or row.get("name") or ""),
                    str(row.get("dm") or ""),
                    str(row.get("desc") or ""),
                )
                if len(matches) >= max_results:
                    break
        return deduplicate_matches(matches, max_results)

    @classmethod
    def _parse_results(cls, url: str, body: bytearray, max_results: int) -> ReverseImageOutput:
        html = body.decode("utf-8", errors="replace")
        parts = urlsplit(url)
        matches = cls.parse_sbi_html(html, max_results, legacy=False)
        label = _label(url) if parts.path == "/search" else ""
        if not matches and not label:
            raise ProviderError("本次识图没有返回对应图片的结果")
        return ReverseImageOutput(engine=cls.engine, matches=matches, tags=[label] if label else [])

    async def _get_client(self) -> AsyncSession:
        if self._client is None:
            try:
                curl_opt, requests = await run_worker(_curl_imports, workers=self._workers)
            except ImportError:
                raise ProviderError("必应识图需要 curl_cffi") from None
            if self._closed:
                raise ProviderError("必应识图已关闭")
            if self._client is None:
                self._client = requests.AsyncSession(
                    impersonate="chrome",
                    trust_env=False,
                    discard_cookies=True,
                    max_clients=4,
                    timeout=self.timeout,
                    headers=self._headers,
                    curl_options={curl_opt.PROXY: self.proxy or "", curl_opt.NOPROXY: "" if self.proxy else "*"},
                )
        return self._client

    async def _fetch(
        self, client: AsyncSession, url: str, cookies: Cookies, image_bytes: bytes | None
    ) -> tuple[bytearray, str]:
        from curl_cffi import CurlMime
        from curl_cffi.curl import CURL_WRITEFUNC_ERROR

        body = bytearray()
        overflow = False

        def collect(chunk: bytes) -> int:
            nonlocal overflow
            if len(body) + len(chunk) > _MAX_PAGE_BYTES:
                overflow = True
                return CURL_WRITEFUNC_ERROR
            body.extend(chunk)
            return len(chunk)

        encoded = await run_worker(base64.b64encode, image_bytes, workers=self._workers) if image_bytes else None
        form = CurlMime() if encoded else None
        try:
            if form is not None:
                form.addpart("imgurl", data=b"")
                form.addpart("cbir", data=b"sbi")
                form.addpart("imageBin", data=encoded)
            response = await client.request(
                "POST" if form else "GET",
                url,
                multipart=form,
                cookies=cookies,
                allow_redirects=False,
                content_callback=collect,
            )
        except OSError:
            if overflow:
                raise ResponseTooLarge from None
            raise
        finally:
            if form is not None:
                form.close()
        target = check_status(response.status_code, response.headers.get("location", ""))
        cookies.update(response.cookies)
        return body, target

    async def _search(self, image_bytes: bytes | None, image_url: str, max_results: int) -> ReverseImageOutput:
        client = await self._get_client()
        from curl_cffi.requests import Cookies

        # 同一张图的上传和结果页需要延续会话，不能在并发识图之间共享 Cookie。
        cookies = Cookies()
        if image_bytes:
            params = {"iss": "sbiupload", "sbisrc": "ImgPicker"}
        else:
            params = {"iss": "sbi", "sbisrc": "UrlPaste", "q": f"imgurl:{image_url}"}
        url = _BING_SBI_URL + "?" + urlencode({"view": "detailv2", "FORM": "SBIVSP", "idpbck": "1", **params})
        for _ in range(4):
            body, target = await self._fetch(client, url, cookies, image_bytes)
            image_bytes = None
            if not target:
                return await run_worker(self._parse_results, url, body, max_results, workers=self._workers)
            url = _result_url(url, target)
        raise ProviderError("必应识图跳转次数过多")

    async def aclose(self) -> None:
        await super().aclose()
        if self._client is not None:
            await self._client.close()
            self._client = None
