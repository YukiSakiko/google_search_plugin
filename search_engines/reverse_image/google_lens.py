"""Google Lens 反向以图搜图引擎（Playwright 同会话上传 + 结果提取）。

两阶段同会话架构:
1. 通过 Playwright 上下文自带的 ``context.request.post("https://lens.google.com/v3/upload")``
   携同登录态 Cookie 上传图片，快速拿到与当前账号绑定的 ``303 Location``
   （``https://www.google.com/search?vsrid=...&udm=26...``），无需模拟点击上传按钮。
2. 在同一 Playwright 上下文中打开该 ``vsrid`` 结果页，提取关联页面链接与可选 AI 概览；
   同时兼容本地持久化目录（WebUI 一键登录）与配置 Cookie 注入（Docker/无头服务器）。
3. 遇到 ``sorry.google.com`` 或 reCAPTCHA 时不做任何绕过，立即标记 ``captcha_triggered=True``
   并进入短期冷却，让上层流水线无缝降级到纯 HTTP 的 Yandex / Bing 引擎。
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
import asyncio
import logging
import math
import re
import time

from ...core.google_common import GOOGLE_INTERNAL_HOSTS, GOOGLE_SEARCH_DOMAINS, normalize_google_language
from ...core.urls import normalize_url, parse_http_url
from .base import (
    MatchCollector,
    ReverseImageMatch,
    ReverseImageOutput,
    detect_image_mime_and_ext,
    parse_cookie_header,
)
from .browser_runtime import (
    BrowserSession,
    acquire,
    bounded_call,
    candidate_channels,
    close_handle,
    close_handles,
    drain_cleanups,
    finish_cleanup,
    launch_session,
    prepare_profile_dir,
    remember_login,
    remove_owned_profile,
)
from .google_lens_auth import headed_launch_error, wait_for_login

logger = logging.getLogger(__name__)

_LENS_UPLOAD_URL = "https://lens.google.com/v3/upload"
_LOGIN_FINISH_TIMEOUT = 5.0
_SEARCH_TABS = 3
_CAPTCHA_ERROR = "Google Lens 需要完成验证，请检查登录状态或稍后重试。"
_CHALLENGE_CSS = '.g-recaptcha, iframe[src*="recaptcha"], form#captcha-form, [name="solveSimpleChallenge"]'
_CHALLENGE_SELECTOR = f"() => !!document.querySelector('{_CHALLENGE_CSS}')"
_RESULT_HOSTS = {"lens.google.com", *GOOGLE_SEARCH_DOMAINS, *("www." + host for host in GOOGLE_SEARCH_DOMAINS)}
_BLOCKED_MEDIA = {"image", "media", "font"}


async def _filter_resources(route: Any) -> None:
    request = route.request
    if request.resource_type in _BLOCKED_MEDIA:
        await route.abort()
        return
    try:
        target = urlparse(request.url)
    except ValueError:
        await route.abort()
        return
    host = target.hostname or ""
    if (
        host in {"google-analytics.com", "doubleclick.net"}
        or host.endswith((".google-analytics.com", ".doubleclick.net"))
        or target.path == "/gen_204"
        or (request.resource_type == "document" and (
            target.scheme != "https" or not any(host == site or host.endswith("." + site) for site in GOOGLE_SEARCH_DOMAINS)
        ))
    ):
        await route.abort()
        return
    await route.continue_()



@contextmanager
def _measure(timings: dict[str, float], stage: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = round(time.perf_counter() - started, 3)


LoginState = Literal["idle", "starting", "waiting", "saving", "logged_in", "error"]

_AIO_LABELS = frozenset({"AI Overview", "AI 概览", "AI 摘要", "AI 概覽"})
# AI 概览文本末尾常见的 UI 按钮噪声行
_AIO_NOISE_LINES = frozenset(
    {
        *_AIO_LABELS,
        "正在生成",
        "正在加载",
        "Loading",
        "Generating",
        "全部显示",
        "显示更多",
        "Show more",
        "Show all",
        "了解详情",
        "Learn more",
        "答得好",
        "答得不好",
        "复制文字",
        "分享",
        "反馈",
        "关于此回答",
    }
)
_SNAPSHOT_OPTIONS = {
    "labels": sorted(_AIO_LABELS),
    "noise": sorted(_AIO_NOISE_LINES),
    "internalHosts": list(GOOGLE_INTERNAL_HOSTS),
    "challengeSelector": _CHALLENGE_CSS,
}
_STABLE_SECONDS = 0.35


class _VerificationRequired(Exception):
    pass


class _ResultRequests:
    """在导航之前监听请求。结果页可能已显示链接，但概览数据仍在下载。"""

    def __init__(self) -> None:
        self._pending: set[Any] = set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._last_change = 0.0

    def _start(self, request: Any) -> None:
        if request.resource_type not in {"xhr", "fetch"}:
            return
        path = urlparse(request.url).path
        if not any(part in path for part in ("/async/", "/search", "batchexecute", "/lens", "/aio")):
            return
        self._pending.add(request)
        self._idle.clear()
        self._last_change = time.monotonic()

    def _finish(self, request: Any) -> None:
        if request in self._pending:
            self._pending.remove(request)
            self._last_change = time.monotonic()
            if not self._pending:
                self._idle.set()

    @contextmanager
    def watch(self, page: Any) -> Iterator[None]:
        handlers = {
            "request": self._start,
            "response": lambda response: self._start(response.request),
            "requestfinished": self._finish,
            "requestfailed": self._finish,
        }
        for name, callback in handlers.items():
            page.on(name, callback)
        try:
            yield
        finally:
            for name, callback in handlers.items():
                page.remove_listener(name, callback)

    @property
    def quiet(self) -> bool:
        return self._idle.is_set() and time.monotonic() - self._last_change >= _STABLE_SECONDS

    async def wait_until_idle(self, deadline: float) -> None:
        async with asyncio.timeout(max(0, deadline - time.monotonic())):
            await self._idle.wait()

# 返回同一次 DOM 读取中得到的概览和外链，避免等待结束时组件已经被替换。
_LENS_RESULT_SNAPSHOT = r"""({limit, labels, noise, internalHosts, challengeSelector}) => {
    if (document.querySelector(challengeSelector)) return {challenge: true, links: []};
    const norm = s => (s || '').replace(/\s+/g, ' ').replace(/\u2060/g, '').trim();
    const visible = e => {
        if (e.closest('[hidden], [aria-hidden="true"]')) return false;
        if (e.checkVisibility) return e.checkVisibility({checkOpacity: true, checkVisibilityCSS: true});
        const style = getComputedStyle(e);
        return e.getClientRects().length > 0 && style.visibility === 'visible' && style.opacity !== '0';
    };
    const meaningful = s => {
        const text = norm(s).replace(/[.。…]+$/, '');
        return text && !noise.includes(text) && !/^\+\d+$/.test(text);
    };
    let aio = '', source = '', pending = false;
    const blocks = document.querySelectorAll('[data-scope-id="turn"], ' +
        ':is(section, [role="region"]):is([aria-label], [aria-labelledby])');
    for (const block of blocks) {
        const turn = block.matches('[data-scope-id="turn"]');
        if (!turn) {
            const labelledBy = (block.getAttribute('aria-labelledby') || '').split(/\s+/);
            const label = norm(labelledBy.map(id => document.getElementById(id)?.textContent || '').join(' ')) ||
                norm(block.getAttribute('aria-label'));
            if (!labels.includes(label)) continue;
        }
        if (!visible(block)) continue;
        pending = true;
        if (block.closest('[aria-busy="true"]') ||
            Array.from(block.querySelectorAll('[aria-busy="true"]')).some(visible)) continue;
        // 标题、按钮和引用链接都可能先于正文出现。
        const nodes = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
        let found = false;
        while (nodes.nextNode()) {
            const node = nodes.currentNode, el = node.parentElement;
            if (el && meaningful(node.textContent) &&
                !el.closest('a, button, [role="button"], [role="heading"], h1,h2,h3,h4,h5,h6, [aria-busy="true"], script, style') &&
                visible(el)) {
                found = true;
                break;
            }
        }
        if (!found) continue;
        aio = block.innerText || '';
        if (aio) { source = turn ? 'turn' : 'labelled-region'; break; }
    }
    const links = [], seen = new Set();
    for (const a of document.querySelectorAll('a[href^="http"]')) {
        if (internalHosts.some(host => a.hostname === host || a.hostname.endsWith('.' + host))) continue;
        if (seen.has(a.href) || !visible(a)) continue;
        const title = norm(a.innerText || a.getAttribute('aria-label') || a.title);
        if (title.length < 2) continue;
        seen.add(a.href);
        links.push({title: title.slice(0, 180), url: a.href});
        if (links.length >= limit * 3) break;
    }
    const busy = pending || Array.from(document.querySelectorAll('[aria-busy="true"]')).some(visible);
    return {aio, source, links, busy};
}"""

# DOM 变化合并到下一帧读取。链接和标题保持稳定且无概览占位时才可提前结束。
_WAIT_FOR_RESULT = r"""options => new Promise(resolve => {
    const snapshot = """ + _LENS_RESULT_SNAPSHOT + r""";
    let timer, frame, lastResult = '', since = 0;
    const finish = result => {
        observer.disconnect();
        clearTimeout(timer);
        clearTimeout(deadline);
        cancelAnimationFrame(frame);
        resolve(result);
    };
    const inspect = () => {
        frame = 0;
        const result = snapshot(options);
        if (result.challenge) return finish(result);
        if (!options.overviewOnly) {
            if (result.links.length || result.aio) return finish({...result, streaming: !!result.aio});
            return;
        }
        clearTimeout(timer);
        if (!result.aio && (!result.links.length || result.busy)) { lastResult = ''; return; }
        const signature = JSON.stringify([result.aio, result.links]);
        const now = performance.now();
        if (signature !== lastResult) { since = now; lastResult = signature; }
        const remaining = options.stableMs - (now - since);
        if (remaining <= 0) return finish(result);
        timer = setTimeout(inspect, Math.ceil(remaining));
    };
    const observer = new MutationObserver(() => {
        if (!frame) frame = requestAnimationFrame(inspect);
    });
    observer.observe(document.documentElement, {
        childList: true, subtree: true, characterData: true, attributes: true,
        attributeFilter: ['href', 'aria-busy', 'aria-hidden', 'hidden', 'style', 'class', 'aria-label',
                          'aria-labelledby', 'data-scope-id']
    });
    const deadline = setTimeout(() => finish(snapshot(options)), options.waitMs);
    inspect();
})"""


def _ensure_hl_param(url: str, hl: str) -> str:
    """确保 Lens 结果页 URL 携带期望的 hl 语言参数。"""
    if not url or not hl:
        return url
    try:
        parsed = urlparse(url)
        qs = parse_qs(parsed.query, keep_blank_values=True)
        qs["hl"] = [hl]
        return urlunparse(parsed._replace(query=urlencode(qs, doseq=True)))
    except ValueError:
        return ""


_AIO_BADGE_COUNT_RE = re.compile(r"^\+\d+$")


def _clean_ai_overview_text(raw_text: str) -> str:
    """清理 AI 概览容器中的零散 UI 按钮文案与引用计数角标。"""
    if not raw_text:
        return ""
    cleaned_lines: list[str] = []
    for line in raw_text.splitlines():
        stripped = " ".join(line.replace("\u2060", "").split())
        label = stripped.rstrip(".。…")
        if not label or label in _AIO_NOISE_LINES or _AIO_BADGE_COUNT_RE.match(label):
            continue
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines).strip()


class GoogleLensReverseEngine:
    """Google Lens 混合引擎（纯 HTTP 上传换 vsrid + Playwright 解析）。"""

    engine = "google_lens"

    def __init__(
        self,
        *,
        enabled: bool = True,
        proxy: str | None = None,
        timeout: int = 25,
        language: str = "zh-CN",
        cookies: str = "",
        profile_dir: str = "",
        default_profile_dir: str = "",
        headless: bool = True,
        browser_channel: str = "auto",
        captcha_cooldown_seconds: int = 300,
        overview_wait_seconds: int = 6,
        idle_close_seconds: float = 300,
    ) -> None:
        self.enabled = enabled
        self.proxy = (proxy or "").strip() or None
        self.timeout = max(int(timeout or 25), 10)
        self.language = normalize_google_language(language)
        self.cookies = (cookies or "").strip()
        self.profile_dir = (profile_dir or "").strip()
        self._default_profile_dir = (default_profile_dir or "").strip()
        self.headless = bool(headless)
        self.browser_channel = (browser_channel or "auto").strip().lower()
        self.captcha_cooldown_seconds = max(int(captcha_cooldown_seconds or 0), 0)
        self.overview_wait_seconds = max(0, min(30, int(overview_wait_seconds)))

        self._lock = asyncio.Lock()
        self._slots = asyncio.Semaphore(_SEARCH_TABS)
        self._blank_pages: list[Any] = []
        self._initial_pages: tuple[Any, ...] = ()
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._idle_seconds = max(0.0, idle_close_seconds)
        self._idle_timer: asyncio.TimerHandle | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._retire_browser = False
        self._search_count = 0
        self._resolved_channel: str | None = None
        self._playwright_missing = False
        self._closed = False
        self._driver_cleanups: set[asyncio.Task[None]] = set()
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._cookies_injected = False
        self._captcha_cooldown_until: float = 0.0

        # WebUI 交互式登录状态机
        self._login_state: LoginState = "idle"
        self._login_message: str = ""
        self._login_task: asyncio.Task[None] | None = None
        self._login_started_event: asyncio.Event | None = None
        self._login_done_event: asyncio.Event | None = None

    async def _upload_for_vsrid_url(self, context: Any, image_bytes: bytes) -> tuple[str, str]:
        """阶段 1: 通过同一 Playwright 上下文携登录态 Cookie 上传图片，返回 (location_url, error)。"""
        mime_type, ext = detect_image_mime_and_ext(image_bytes)
        if not mime_type:
            return "", "不支持的图片格式"
        resp = await context.request.post(
            _LENS_UPLOAD_URL,
            params={
                "hl": self.language,
                "re": "df",
                "st": str(int(time.time() * 1000)),
                "vpw": "1280",
                "vph": "800",
                "ep": "gsbubb",
            },
            multipart={
                "encoded_image": {
                    "name": f"image.{ext}",
                    "mimeType": mime_type,
                    "buffer": image_bytes,
                }
            },
            max_redirects=0,
            timeout=self.timeout * 1000,
        )
        try:
            loc = str(resp.headers.get("location") or "").strip()
            if resp.status in (403, 429) or self._is_sorry_page(loc, ""):
                return "", _CAPTCHA_ERROR
            if resp.status in (301, 302, 303, 307, 308) and loc:
                result = normalize_url(loc, _LENS_UPLOAD_URL)
                target = urlparse(result)
                if target.scheme != "https" or target.netloc not in _RESULT_HOSTS:
                    return "", "Google Lens 返回了无效的结果地址"
                return _ensure_hl_param(result, self.language), ""
            return "", f"Google Lens 上传未返回跳转地址 (HTTP {resp.status})"
        finally:
            await close_handle(resp, "dispose")

    async def _start_driver(self) -> Any:
        if self._playwright_missing:
            raise ImportError("playwright")
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            self._playwright_missing = True
            raise
        return await async_playwright().start()

    async def _drain_cleanups(self) -> None:
        await drain_cleanups(self._driver_cleanups)

    async def _open_browser(self, profile_dir: str, *, headless: bool) -> BrowserSession:
        # 上一次取消的启动可能还持有相同目录的锁。
        await self._drain_cleanups()
        if profile_dir:
            await asyncio.to_thread(self._prepare_profile, Path(profile_dir))
        channels = candidate_channels(self.browser_channel)
        if self._resolved_channel:
            preferred = None if self._resolved_channel == "chromium" else self._resolved_channel
            channels = [preferred] + [ch for ch in channels if ch != preferred]
        async with asyncio.timeout(15):
            session = await acquire(
                launch_session(
                    self._start_driver,
                    channels=channels,
                    profile_dir=profile_dir,
                    language=self.language,
                    proxy=self.proxy,
                    headless=headless,
                ),
                BrowserSession.close,
                self._driver_cleanups,
            )
        self._resolved_channel = session.channel or "chromium"
        return session

    async def _ensure_context(self) -> Any:
        if self._retire_browser:
            await self._close_search_browser()
        if self._context is not None:
            return self._context

        session = await self._open_browser(self.profile_dir, headless=self.headless)
        self._context, self._browser, self._playwright = session.context, session.browser, session.driver
        self._initial_pages = tuple(session.context.pages)
        context_id = id(session.context)

        def disconnected(*_: Any) -> None:
            if id(self._context) == context_id:
                self._retire_browser = True

        try:
            session.context.on("close", disconnected)
            if session.browser is not None:
                session.browser.on("disconnected", disconnected)
            await session.context.route("**/*", _filter_resources)
            await self._inject_cookies_once()
        except BaseException:
            await self._close_search_browser()
            raise
        logger.info(
            "Google Lens 浏览器就绪 (channel=%s, persistent=%s, headless=%s)",
            self._resolved_channel, bool(self.profile_dir), self.headless,
        )
        return self._context

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_close(self) -> None:
        self._cancel_idle_timer()
        if self._context is None or self._closed:
            return

        async def retire() -> None:
            async with self._lock:
                if self._idle_timer is timer:
                    await self._close_search_browser()

        def expire() -> None:
            self._idle_task = asyncio.create_task(retire())

        timer = asyncio.get_running_loop().call_later(self._idle_seconds, expire)
        self._idle_timer = timer

    @property
    def auth_mode(self) -> Literal["profile", "cookies"]:
        return "profile" if self.profile_dir else "cookies"

    async def _inject_cookies_once(self) -> None:
        if self.auth_mode == "profile" or self._cookies_injected or self._context is None:
            return
        cookies = parse_cookie_header(self.cookies)
        if cookies:
            await self._context.add_cookies(cookies)
        self._cookies_injected = True

    @staticmethod
    def _is_sorry_page(url: str, html_snippet: str) -> bool:
        low_url = (url or "").lower()
        if "sorry.google.com" in low_url or "/sorry/" in low_url:
            return True
        low_html = (html_snippet or "")[:12000].lower()
        return (
            "g-recaptcha" in low_html
            or "recaptcha/enterprise" in low_html
            or "solvesimplechallenge" in low_html
        )

    async def _extract_from_page(
        self, page: Any, max_results: int, requests: _ResultRequests | None = None,
    ) -> tuple[list[ReverseImageMatch], str]:
        """从已加载的 Google Lens 结果页提取外链与可选 AI 概览。"""
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError

        started = time.monotonic()
        options = {**_SNAPSHOT_OPTIONS, "limit": max(max_results, 5), "stableMs": _STABLE_SECONDS * 1000}

        async def wait_for_result(overview_only: bool, seconds: float) -> dict:
            timeout_ms = max(1, math.ceil(seconds * 1000))
            try:
                handle = await page.wait_for_function(
                    _WAIT_FOR_RESULT,
                    arg={**options, "overviewOnly": overview_only, "waitMs": timeout_ms},
                    timeout=timeout_ms,
                )
            except PlaywrightTimeoutError:
                return {}
            try:
                return await handle.json_value()
            finally:
                await close_handle(handle, "dispose")

        payload = await wait_for_result(False, min(self.timeout, 10))
        if payload.get("challenge"):
            raise _VerificationRequired
        pending = payload.get("streaming") or (payload.get("links") and not payload.get("aio"))
        if pending and self.overview_wait_seconds:
            deadline = time.monotonic() + self.overview_wait_seconds
            remaining = self.overview_wait_seconds
            while remaining > 0:
                later = await wait_for_result(True, remaining)
                if not later or later.get("challenge") or requests is None or requests.quiet:
                    break
                try:
                    await requests.wait_until_idle(deadline)
                except TimeoutError:
                    later = {}
                    break
                remaining = deadline - time.monotonic()
            if not later:
                # 等概览期间可能陆续出现更多外链，返回页面的最新结果。
                later = await page.evaluate(_LENS_RESULT_SNAPSHOT, options)
            if later:
                if later.get("challenge"):
                    raise _VerificationRequired
                payload = {
                    **later,
                    "aio": later.get("aio") or payload.get("aio"),
                    "links": (later.get("links") or []) + payload.get("links", []),
                }

        collector = MatchCollector(max_results, self.engine)
        for item in payload.get("links") or []:
            collector.add(parse_http_url(item.get("url")), str(item.get("title") or ""))
            if collector.full:
                break
        ai_overview = _clean_ai_overview_text(str(payload.get("aio") or ""))
        logger.info(
            "Google Lens 提取：概览=%s，关联网页=%d，等待 %.2f 秒",
            payload.get("source") if ai_overview else "未读到",
            len(collector.matches),
            time.monotonic() - started,
        )
        return collector.matches, ai_overview

    def is_login_active(self) -> bool:
        return self._login_state in {"starting", "waiting", "saving"} or bool(
            self._login_task and not self._login_task.done()
        )

    def cooldown_remaining_seconds(self) -> int:
        remaining = math.ceil(self._captcha_cooldown_until - time.monotonic())
        return max(remaining, 0)

    def login_target_profile_dir(self) -> str:
        return self.profile_dir or self._default_profile_dir

    def _prepare_profile(self, path: Path) -> None:
        prepare_profile_dir(path, Path(self._default_profile_dir) if self._default_profile_dir else None)

    def _remove_owned_profile(self, path: Path) -> bool:
        return remove_owned_profile(path, Path(self._default_profile_dir) if self._default_profile_dir else None)

    def has_saved_profile(self) -> bool:
        target = self.login_target_profile_dir()
        if not target:
            return False
        root = Path(target)
        if not root.is_dir():
            return False
        candidates = (
            root / "Default" / "Network" / "Cookies",
            root / "Default" / "Cookies",
            root / "Local State",
        )
        try:
            return any(path.is_file() and path.stat().st_size > 0 for path in candidates)
        except OSError:
            return False

    def get_login_snapshot(self) -> dict[str, Any]:
        return {
            "state": self._login_state,
            "auth_mode": self.auth_mode,
            "message": self._login_message,
            "active": self.is_login_active(),
            "has_cookies_config": bool(self.cookies),
            "has_saved_profile": self.has_saved_profile(),
            "profile_dir": self.login_target_profile_dir(),
            "cooldown_remaining": self.cooldown_remaining_seconds(),
        }

    async def start_interactive_login(self) -> None:
        """启动本机有头浏览器窗口供用户登录 Google（8s 内立即返回，兼容 WebUI 超时限制）。"""
        if self.is_login_active():
            return

        target_dir = self.login_target_profile_dir()
        if not target_dir:
            self._login_state = "error"
            self._login_message = "未配置有效的本地持久化目录，无法启动本地登录窗口。"
            return

        # 释放可能占用同一 user_data_dir 的无头搜索上下文
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=2.5)
        except TimeoutError:
            self._login_state = "error"
            self._login_message = "当前有以图搜图请求正在执行，请稍后再点击打开登录窗口。"
            return

        try:
            if self._closed or self.is_login_active():
                return
            if self._active:
                self._login_state = "error"
                self._login_message = "当前正在识别图片，请稍后再打开登录窗口。"
                return
            await self._close_search_browser()
            if self._closed:
                return
            self._login_state = "starting"
            self._login_message = "正在启动本机浏览器登录窗口..."
            self._login_started_event = started = asyncio.Event()
            self._login_done_event = asyncio.Event()
            self._login_task = asyncio.create_task(
                self._run_interactive_login(target_dir),
                name="google-lens-webui-login",
            )
        finally:
            self._lock.release()

        # 短暂等待启动结果（最多 2.5s），让 WebUI 首屏就能看到“窗口已打开”或明确的报错提示
        try:
            await asyncio.wait_for(started.wait(), timeout=2.5)
        except TimeoutError:
            pass

    async def _run_interactive_login(self, target_dir: str) -> None:
        done = self._login_done_event or asyncio.Event()
        started = self._login_started_event or asyncio.Event()

        def ready() -> None:
            self._login_state = "waiting"
            self._login_message = "请在浏览器中登录 Google，完成后直接关闭窗口或点击「完成并保存登录态」。"
            started.set()

        def saving() -> None:
            self._login_state = "saving"
            self._login_message = "正在保存登录态并关闭窗口..."

        try:
            session = await self._open_browser(target_dir, headless=False)
            try:
                detected = await wait_for_login(session.context, self.language, done, ready, saving)
            finally:
                await session.close()
            if detected:
                self.profile_dir = target_dir
                if self._default_profile_dir:
                    await asyncio.to_thread(remember_login, Path(target_dir), Path(self._default_profile_dir))
                self._captcha_cooldown_until = 0.0
                self._login_state = "logged_in"
                self._login_message = "已检测到 Google 账号登录信息并保存至本地目录。"
            else:
                self._login_state = "idle"
                self._login_message = "浏览器窗口已关闭，尚未确认是否已登录 Google 账号。"
        except asyncio.CancelledError:
            self._login_state = "idle"
            self._login_message = "登录会话已取消。"
            raise
        except Exception as exc:  # noqa: BLE001 - 浏览器驱动错误不能原样返回给登录组件。
            logger.warning("Google Lens 登录失败：%s", type(exc).__name__)
            self._login_state = "error"
            self._login_message = headed_launch_error(exc)
        finally:
            started.set()
            self._login_task = self._login_done_event = self._login_started_event = None

    _format_headed_launch_error = staticmethod(headed_launch_error)

    async def finish_interactive_login(self) -> None:
        """结束交互式登录；窗口卡住时取消会话并等待其 finally 释放浏览器。"""
        if self._login_done_event is not None:
            self._login_done_event.set()
        task = self._login_task
        if task is None or task.done():
            return
        if not (await asyncio.wait({task}, timeout=_LOGIN_FINISH_TIMEOUT))[0]:
            task.cancel()
            if not (await asyncio.wait({task}, timeout=_LOGIN_FINISH_TIMEOUT))[0]:
                raise TimeoutError("登录窗口尚未退出，暂不能使用其资料目录")
        if not task.cancelled():
            task.exception()

    async def reset_login_state(self) -> None:
        """清除本地持久化目录与风控冷却状态。"""
        async with self._lock:
            if self._closed:
                return
            if self._active:
                self._login_state = "error"
                self._login_message = "当前正在识别图片，请稍后再重置。"
                return
            await self._stop_interactive_login()
            await self._close_search_browser()
            await self._drain_cleanups()
            self._captcha_cooldown_until = 0.0
            self._login_state = "idle"
            self._login_message = "已重置冷却时间。"
            target_dir = self.login_target_profile_dir()
            if target_dir and await asyncio.to_thread(Path(target_dir).exists):
                cleanup = asyncio.create_task(asyncio.to_thread(self._remove_owned_profile, Path(target_dir)))
                try:
                    removed = await finish_cleanup(cleanup)
                except OSError as exc:
                    self._login_state = "error"
                    self._login_message = f"未能清除浏览器资料目录：{type(exc).__name__}"
                    raise
                self._login_message = (
                    "已清除插件创建的浏览器资料并重置冷却时间。"
                    if removed else "已重置冷却时间。该目录不是插件创建的专用目录，已保留其中的资料。"
                )

    async def _stop_interactive_login(self) -> None:
        task = self._login_task
        if task is not None and not task.done() and self._login_state == "starting":
            task.cancel()
        await self.finish_interactive_login()
        # 在刚创建未获得调度时就被取消的任务不会进入 finally。
        self._login_task = self._login_done_event = self._login_started_event = None

    async def _take_page(self, context: Any) -> Any:
        while self._blank_pages:
            page = self._blank_pages.pop()
            if not page.is_closed() and page.url == "about:blank":
                return page
            await close_handle(page)
        return await acquire(context.new_page(), close_handle, self._driver_cleanups)

    async def _return_page(self, page: Any, reusable: bool) -> None:
        if page is None:
            return
        if reusable and not self._closed and not self._retire_browser and not self.cooldown_remaining_seconds():
            try:
                await bounded_call(page.goto("about:blank", wait_until="commit", timeout=2500), 3)
                if not page.is_closed() and page.url == "about:blank" and len(self._blank_pages) < _SEARCH_TABS:
                    self._blank_pages.append(page)
                    return
            except Exception as exc:  # noqa: BLE001 - 异常页面不得交给下一次搜索。
                logger.debug("重置 Lens 标签页失败：%s", type(exc).__name__)
        if not await close_handle(page):
            self._retire_browser = True

    async def _close_orphan_pages(self, released: Any) -> None:
        # 最后一个搜索退出后才枚举，避免误关其他并发请求的标签页。
        pages = getattr(self._context, "pages", ())
        orphans = [
            page for page in pages
            if page is not released and page not in self._initial_pages and page not in self._blank_pages
        ]
        if orphans and not all(await asyncio.gather(*(close_handle(page) for page in orphans))):
            self._retire_browser = True

    def _unavailable(self) -> ReverseImageOutput | None:
        if self._closed or not self.enabled:
            return ReverseImageOutput(engine="google_lens", error="Google Lens 已关闭")
        if self.is_login_active():
            return ReverseImageOutput(
                engine="google_lens",
                error="Google Lens 正在执行 WebUI 交互式登录，暂由备用引擎处理",
            )
        if self._retire_browser and self._active:
            return ReverseImageOutput(engine=self.engine, error="Google Lens 浏览器正在重启")
        if remaining := self.cooldown_remaining_seconds():
            return ReverseImageOutput(
                engine="google_lens",
                captcha_triggered=True,
                error=f"Google Lens 处于风控冷却期（剩余 {remaining}s），已直接交由备用引擎",
            )
        return None

    def _challenge(self) -> ReverseImageOutput:
        self._captcha_cooldown_until = time.monotonic() + self.captcha_cooldown_seconds
        logger.warning("Google Lens 需要验证码，改用备用引擎")
        return ReverseImageOutput(engine=self.engine, captcha_triggered=True, error=_CAPTCHA_ERROR)

    async def search(
        self,
        *,
        image_bytes: bytes | None = None,
        image_url: str = "",
        max_results: int = 8,
    ) -> ReverseImageOutput:
        """执行 Google Lens 反向以图搜图。"""
        if not image_bytes:
            return ReverseImageOutput(engine="google_lens", error="缺少图片数据")
        if unavailable := self._unavailable():
            return unavailable
        started = time.perf_counter()
        async with self._slots:
            timings: dict[str, float] = {}
            cold = False
            acquired = False
            reusable = False
            page: Any = None
            try:
                async with self._lock:
                    if unavailable := self._unavailable():
                        return unavailable
                    timings["排队"] = round(time.perf_counter() - started, 3)
                    cold = self._context is None
                    self._cancel_idle_timer()
                    with _measure(timings, "浏览器就绪"):
                        context = await self._ensure_context()
                    self._active += 1
                    self._idle.clear()
                    self._search_count += 1
                    acquired = True
                    if self._closed:
                        return ReverseImageOutput(engine=self.engine, error="Google Lens 已关闭")

                with _measure(timings, "上传"):
                    vsrid_url, upload_err = await self._upload_for_vsrid_url(context, image_bytes)
                if upload_err == _CAPTCHA_ERROR or self._is_sorry_page(vsrid_url, ""):
                    return self._challenge()
                if upload_err or not vsrid_url:
                    return ReverseImageOutput(engine=self.engine, error=upload_err or "上传未拿到结果地址")

                page = await self._take_page(context)
                requests = _ResultRequests()
                with requests.watch(page):
                    with _measure(timings, "导航"):
                        await page.goto(vsrid_url, wait_until="domcontentloaded", timeout=self.timeout * 1000)
                        if urlparse(page.url).hostname == "accounts.google.com":
                            return ReverseImageOutput(engine=self.engine, error="Google Lens 需要登录 Google 账号")
                        if self._is_sorry_page(page.url, "") or await page.evaluate(_CHALLENGE_SELECTOR):
                            return self._challenge()

                    with _measure(timings, "提取"):
                        matches, ai_overview = await self._extract_from_page(page, max_results, requests)
                reusable = True
                return ReverseImageOutput(
                    engine="google_lens",
                    matches=matches,
                    ai_overview=ai_overview,
                )
            except _VerificationRequired:
                return self._challenge()
            except asyncio.CancelledError:
                if acquired:
                    self._retire_browser = True
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Google Lens 搜索失败：%s", type(exc).__name__)
                # 浏览器上下文异常断开时重置，确保下次调用能自动恢复
                if isinstance(exc, BrokenPipeError) or any(
                    word in str(exc).lower() for word in ("closed", "target", "disconnected", "crashed")
                ):
                    self._retire_browser = True
                reason = (
                    "当前麦麦环境未安装 Playwright"
                    if isinstance(exc, ImportError)
                    else f"浏览器搜索失败：{type(exc).__name__}"
                )
                return ReverseImageOutput(engine="google_lens", error=reason)
            finally:
                if acquired:
                    await finish_cleanup(asyncio.create_task(self._finish_search(page, reusable)))
                logger.info(
                    "Google Lens 耗时：%s，阶段（秒）=%s，总计=%.3fs",
                    "冷启动" if cold else "复用浏览器", timings, time.perf_counter() - started,
                )

    async def _finish_search(self, page: Any, reusable: bool) -> None:
        await self._return_page(page, reusable)
        async with self._lock:
            self._active -= 1
            if self._active:
                return
            self._idle.set()
            await self._close_orphan_pages(page)
            if self._retire_browser or self._search_count >= 100 or self.cooldown_remaining_seconds():
                await self._close_search_browser()
            else:
                self._schedule_idle_close()

    async def _close_search_browser(self) -> None:
        """仅关闭无头/搜索用 Playwright 上下文。"""
        self._cancel_idle_timer()
        self._search_count = 0
        self._retire_browser = False
        self._blank_pages.clear()
        self._initial_pages = ()
        ctx, self._context = self._context, None
        browser, self._browser = self._browser, None
        pw, self._playwright = self._playwright, None
        self._cookies_injected = False

        await close_handles(ctx, browser, pw)

    async def aclose(self) -> None:
        """释放所有 Playwright 浏览器资源（含搜索上下文与交互式登录窗口）。"""
        self._closed = True
        await finish_cleanup(asyncio.create_task(self._shutdown()))

    async def _shutdown(self) -> None:
        try:
            await asyncio.wait_for(self._idle.wait(), timeout=3)
        except TimeoutError:
            logger.debug("等待 Google Lens 标签页退出超时，继续关闭浏览器")
        async with self._lock:
            try:
                await self._stop_interactive_login()
            except TimeoutError:
                logger.warning("Google Lens 登录窗口关闭超时")
            finally:
                await self._close_search_browser()
        if self._idle_task is not None:
            await self._idle_task
        await self._drain_cleanups()
