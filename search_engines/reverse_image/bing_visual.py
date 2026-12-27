"""通过隔离浏览器上传图片，只解析本次 Bing 识图面板的来源卡片。"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ...core.image_media import detect_image_mime_and_ext
from ...core.urls import decode_bing_redirect, is_http_url
from .base import (
    ReverseImageMatch,
    ReverseImageOutput,
    deduplicate_matches,
    is_bing_internal_url,
    normalize_match_url,
)
from .browser_runtime import BrowserSession, acquire, candidate_channels, launch_session
from .http_base import ChallengeError, ProviderError

logger = logging.getLogger(__name__)
_ENTRY = "https://explore.microsoft.com/en-us/bing/visual-search/"
_CARDS = "#mmwebvsi .iacfmit, .acfMmWebVsi .iacfmit"
_CHALLENGE = re.compile(r"one last step|verify (?:you are|you're) human|请验证您是人类|验证码", re.I)
_READ_CARDS = """(elements, limit) => elements.slice(0, limit * 3).map(card => {
    const heading = card.querySelector('.iacf_tt a, .iacf_tt');
    const source = card.querySelector('a.iacf_dm[href], .iacf_dm a[href]');
    return {
        title: (heading?.title || heading?.innerText || '').slice(0, 256),
        href: source?.href || '',
    };
})"""


def _bing_page(url: str, path: str) -> bool:
    if not is_http_url(url):
        return False
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc == "www.bing.com" and parsed.path == path


def _image_id(url: str) -> str:
    if not _bing_page(url, "/search"):
        return ""
    try:
        ids = parse_qs(urlsplit(url).query, max_num_fields=128).get("bcid", [])
    except ValueError:
        return ""
    return ids[0] if len(ids) == 1 else ""


def _upload_form(url: str) -> bool:
    if not _bing_page(url, "/images/search"):
        return False
    fields = parse_qs(urlsplit(url).query)
    return fields.get("iss") == ["sbiupload"]


def _upload_result(response: Any) -> bool:
    """通用图片首页也返回 200。仅接受上传表单在同一次导航产生的识图结果。"""
    if response.status != 200 or response.request.resource_type != "document" or not _image_id(response.url):
        return False
    request = response.request.redirected_from
    for _ in range(4):
        if request is None or not _bing_page(request.url, "/images/search"):
            return False
        if request.method == "POST":
            return _upload_form(request.url)
        request = request.redirected_from
    return False


def _matches(cards: list[dict[str, str]], limit: int) -> list[ReverseImageMatch]:
    matches = []
    for card in cards:
        url = normalize_match_url(decode_bing_redirect(card.get("href", "")))
        if url and not is_bing_internal_url(url):
            matches.append(ReverseImageMatch(title=card.get("title", ""), url=url))
    return deduplicate_matches(matches, limit)


class BingVisualEngine:
    engine = "bing"

    def __init__(
        self, *, enabled: bool = True, proxy: str | None = None, timeout: int = 20, browser_channel: str = "auto"
    ) -> None:
        self.enabled = enabled
        self.proxy = proxy
        self.timeout = max(1, timeout)
        self._channels = candidate_channels(browser_channel)
        self._lock = asyncio.Lock()
        self._cleanups: set[asyncio.Task[None]] = set()
        self._closed = False
        self._cooldown_until = 0.0

    async def _launch(self) -> BrowserSession:
        from playwright.async_api import async_playwright

        return await acquire(
            launch_session(
                async_playwright().start,
                channels=self._channels,
                profile_dir="",
                language="en-US",
                proxy=self.proxy,
                headless=True,
            ),
            BrowserSession.close,
            self._cleanups,
        )

    async def _read_matches(self, page: Any, image_id: str, max_results: int) -> ReverseImageOutput:
        from playwright.async_api import Error

        # 结果页可能再次导航才显示识图面板。不要抓取下方的通用网页、广告或推荐流。
        deadline = time.monotonic() + 6
        label = ""
        while time.monotonic() < deadline:
            try:
                if _image_id(page.url) == image_id:
                    preview = await page.evaluate("() => (document.body?.innerText || '').slice(0, 1600)")
                    if _CHALLENGE.search(preview):
                        raise ChallengeError("必应需要验证")
                    rows = await page.locator(_CARDS).evaluate_all(_READ_CARDS, max_results)
                    if _image_id(page.url) != image_id:
                        raise ProviderError("必应识图页面已更换")
                    matches = _matches(rows, max_results)
                    query = parse_qs(urlsplit(page.url).query).get("q", [""])[0].strip()
                    if query.lower() not in {
                        "image",
                        "image search",
                        "visual search",
                        "bing visual search",
                        "search by image",
                    }:
                        if "://" not in query and len(query) <= 96 and not query.lower().startswith("imgurl:"):
                            label = " ".join(query.split())
                    if matches:
                        return ReverseImageOutput(engine=self.engine, matches=matches, tags=[label] if label else [])
            except Error:
                if page.is_closed():
                    raise
            await asyncio.sleep(0.2)
        if label and _image_id(page.url) == image_id:
            return ReverseImageOutput(engine=self.engine, tags=[label])
        raise ProviderError("本次识图没有返回对应图片的结果")

    async def _browse(self, session: BrowserSession, data: bytes, max_results: int) -> ReverseImageOutput:
        mime, ext = detect_image_mime_and_ext(data)
        # 拦截该页面的所有网络请求会影响第二次导航，识图面板可能无法加载。
        # 使用无登录信息的临时会话，仅向核验过的官方上传表单提交字节。
        page = await session.context.new_page()
        await page.goto(_ENTRY, wait_until="domcontentloaded")
        if not page.url.startswith(_ENTRY):
            raise ProviderError("必应识图入口发生变化")
        # 服务器预渲染阶段已有文件框，但此时选择文件不会触发上传。
        await page.wait_for_function(
            """() => document.body.innerText.includes("Free Visual Search Tool") &&
                document.querySelector('form[action^="https://www.bing.com/images/search?"] input[name=imageBin]')"""
        )
        if _CHALLENGE.search(await page.evaluate("() => document.body.innerText.slice(0, 1200)")):
            raise ChallengeError("必应需要验证")
        async with page.expect_file_chooser(timeout=3500) as pending:
            await page.get_by_text("Browse", exact=True).first.click(timeout=3000)
        chooser = await pending.value
        form = page.locator("form:has(input[name=imageBin])").first
        action = await form.evaluate("form => form.action")
        if not page.url.startswith(_ENTRY) or not _upload_form(action):
            raise ProviderError("必应识图上传地址发生变化")
        ready = asyncio.Event()
        result_id = ""
        blocked = False

        def on_response(response: Any) -> None:
            nonlocal result_id, blocked
            if response.request.resource_type != "document" or response.frame != page.main_frame:
                return
            if _upload_result(response):
                result_id = _image_id(response.url)
                ready.set()
            elif response.status in {403, 429} or _bing_page(response.url, "/images"):
                blocked = response.status in {403, 429}
                ready.set()

        page.on("response", on_response)
        try:
            await chooser.set_files({"name": f"image.{ext}", "mimeType": mime, "buffer": data})
            await ready.wait()
        finally:
            page.remove_listener("response", on_response)
        if blocked:
            raise ChallengeError("必应需要验证")
        if not result_id:
            raise ProviderError("必应未返回本次图片的结果页")
        return await self._read_matches(page, result_id, max_results)

    async def search(
        self, *, image_bytes: bytes | None = None, image_url: str = "", max_results: int = 8
    ) -> ReverseImageOutput:
        if self._closed or not self.enabled:
            return ReverseImageOutput(engine=self.engine, error="必应识图未启用")
        if not image_bytes or not detect_image_mime_and_ext(image_bytes)[0]:
            return ReverseImageOutput(engine=self.engine, error="请提供有效的图片数据")
        if max_results < 1:
            return ReverseImageOutput(engine=self.engine)
        try:
            async with asyncio.timeout(self.timeout), self._lock:
                if self._closed:
                    return ReverseImageOutput(engine=self.engine, error="必应识图已关闭")
                if self._cooldown_until > time.monotonic():
                    return ReverseImageOutput(engine=self.engine, captcha_triggered=True, error="必应识图处于冷却期")
                session = await self._launch()
                try:
                    return await self._browse(session, image_bytes, max_results)
                finally:
                    await session.close()
        except ChallengeError:
            self._cooldown_until = time.monotonic() + 60
            return ReverseImageOutput(engine=self.engine, captcha_triggered=True, error="必应需要验证")
        except ProviderError as exc:
            error = str(exc)
        except ImportError:
            error = "必应识图需要 Playwright 和浏览器"
        except TimeoutError:
            error = "必应识图超时"
        except Exception as exc:
            logger.warning("必应识图失败 (%s)", type(exc).__name__)
            error = "暂时无法读取必应识图结果"
        return ReverseImageOutput(engine=self.engine, error=error)

    async def aclose(self) -> None:
        self._closed = True
        async with self._lock:
            if self._cleanups:
                await asyncio.gather(*tuple(self._cleanups), return_exceptions=True)
