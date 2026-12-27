"""Google Lens 交互式登录。仅检查认证 Cookie 的名称，不保存或记录其内容。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
import asyncio
import logging

from .browser_runtime import bounded_call

logger = logging.getLogger(__name__)
_AUTH_COOKIES = frozenset({"SID", "HSID", "SSID", "SAPISID", "__Secure-1PSID", "__Secure-3PSID"})
_LOGIN_MAX_WAIT_SECONDS = 15 * 60


def has_auth_cookie(cookies: list[dict[str, Any]]) -> bool:
    return any(cookie.get("name") in _AUTH_COOKIES for cookie in cookies)


async def _authenticated(context: Any) -> bool | None:
    try:
        cookies = await bounded_call(context.cookies("https://www.google.com"), 2)
    except Exception as exc:  # noqa: BLE001 - 兼容不同浏览器驱动的关闭异常。
        # 直接关窗时上下文先失效，此时保留窗口打开期间的最后一次判断。
        logger.debug("Google Lens 登录状态暂不可读：%s", type(exc).__name__)
        return None
    return has_auth_cookie(cookies)


async def wait_for_login(
    context: Any,
    language: str,
    done: asyncio.Event,
    on_ready: Callable[[], None],
    on_saving: Callable[[], None],
) -> bool:
    changed = asyncio.Event()
    context.on("close", lambda *_: done.set())

    def watch(page: Any) -> None:
        page.on("framenavigated", lambda *_: changed.set())

    context.on("page", watch)
    if context.pages:
        page = context.pages[0]
        watch(page)
    else:
        page = await context.new_page()

    async def detect() -> bool:
        while not done.is_set():
            changed.clear()
            if await _authenticated(context):
                return True
            try:
                await asyncio.wait_for(changed.wait(), timeout=2)
            except TimeoutError:
                continue
        return False

    monitor = asyncio.create_task(detect())
    try:
        try:
            await page.goto(f"https://www.google.com/?hl={language}", wait_until="domcontentloaded", timeout=15000)
        except Exception as exc:  # noqa: BLE001 - 导航失败时仍允许用户手动登录。
            logger.warning("Google Lens 登录页未能打开，保留窗口供手动操作：%s", type(exc).__name__)
        on_ready()
        try:
            await asyncio.wait_for(done.wait(), timeout=_LOGIN_MAX_WAIT_SECONDS)
        except TimeoutError:
            logger.info("Google Lens 登录窗口超过 15 分钟未关闭，结束会话")
        on_saving()
        done.set()
        changed.set()
        seen = await monitor
        final = await _authenticated(context)
        return seen if final is None else final
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)


def headed_launch_error(exc: Exception) -> str:
    message = str(exc).lower()
    if isinstance(exc, ImportError):
        return "当前环境未安装 Playwright，请在麦麦的运行环境中安装后重新加载插件。"
    if any(hint in message for hint in ("missing x server", "no display", "$display", "ozone_platform", "headless")):
        return (
            "当前运行环境无图形界面，无法打开登录窗口。"
            "请填写 Google Lens 登录 Cookie，或使用免登录的 Yandex 和 Bing。"
        )
    if "singleton" in message or "user data directory is already in use" in message:
        return "浏览器资料目录正被占用，请先关闭使用该目录的浏览器窗口。"
    return "启动本机浏览器失败，请检查浏览器安装情况和资料目录权限。"
