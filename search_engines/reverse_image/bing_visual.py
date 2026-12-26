"""Bing Visual Search，通过本服务的图片上传或公网链接独立检索。"""

from __future__ import annotations

import base64
from urllib.parse import parse_qs, urlsplit

import aiohttp

from ...core.urls import normalize_url
from ...core.workers import run_worker
from .base import (
    ReverseImageMatch,
    ReverseImageOutput,
    deduplicate_matches,
    extract_domain,
    is_bing_internal_url,
    json_attributes,
    normalize_match_url,
)
from .http_base import ChallengeError, HttpReverseImageEngine, ProviderError

_BING_UPLOAD = "https://www.bing.com/images/detail/search"
_BING_SEARCH = "https://www.bing.com/images/search"


class BingVisualEngine(HttpReverseImageEngine):
    engine = "bing"
    label = "Bing"
    referer = "https://www.bing.com/visualsearch"

    @staticmethod
    def parse_sbi_html(html_text: str, max_results: int = 8) -> list[ReverseImageMatch]:
        """从 Bing SBI 页面元素 ``[m]`` JSON 属性中提取关联页面。"""
        matches: list[ReverseImageMatch] = []
        seen = set()
        for data in json_attributes(html_text, "m", ("purl", "hostPageUrl")):
            purl = normalize_match_url(str(data.get("purl") or data.get("hostPageUrl") or ""))
            if not purl or purl in seen or is_bing_internal_url(purl):
                continue
            seen.add(purl)
            title = str(data.get("t") or data.get("name") or "").strip()
            domain = str(data.get("dm") or "").strip() or extract_domain(purl)
            snippet = str(data.get("desc") or "").strip()
            matches.append(
                ReverseImageMatch(
                    title=title,
                    url=purl,
                    source=domain,
                    snippet=snippet,
                )
            )

            if len(matches) >= max_results:
                break
        return deduplicate_matches(matches, max_results)

    @staticmethod
    def _result_url(location: str) -> str:
        result = normalize_url(location, _BING_UPLOAD)
        parsed = urlsplit(result)
        token = parse_qs(parsed.query).get("insightsToken")
        if (
            parsed.scheme != "https"
            or parsed.netloc != "www.bing.com"
            or parsed.path != "/images/search"
            or not token
        ):
            raise ProviderError("未获得对应图片的搜索结果页")
        return result

    @classmethod
    def _parse_results(cls, body: bytes, max_results: int) -> ReverseImageOutput:
        html = body.decode("utf-8", errors="replace")
        head = html[:16000].lower()
        if any(term in head for term in ("captcha-form", "challenge-form", "login.live.com/login")):
            raise ChallengeError("需要登录或完成验证")
        return ReverseImageOutput(engine=cls.engine, matches=cls.parse_sbi_html(html, max_results))

    async def _search(
        self, session: aiohttp.ClientSession, image_bytes: bytes | None, image_url: str, max_results: int
    ) -> ReverseImageOutput:
        if image_bytes:
            form = aiohttp.FormData()
            form.add_field("imageBin", base64.b64encode(image_bytes).decode("ascii"), content_type="text/plain")
            form.add_field("imageSize", str(len(image_bytes)))
            upload = await self.request(
                session, _BING_UPLOAD, form=form,
                params={"iss": "sbiupload", "form": "SBIVSP", "sbisrc": "ImgPaste", "view": "detailv2"},
            )
            response = await self.request(session, self._result_url(upload.redirect)) if upload.redirect else upload
        else:
            response = await self.request(
                session, _BING_SEARCH,
                params={"view": "detailv2", "iss": "sbi", "form": "SBIVSP", "q": f"imgurl:{image_url}"},
            )
        # 有些地区会跳回通用图片首页，其推荐图与本次检索无关。
        if response.redirect:
            raise ProviderError("未获得对应图片的搜索结果页")
        return await run_worker(self._parse_results, response.body, max_results, workers=self._workers)
