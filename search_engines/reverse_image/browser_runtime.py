"""识图浏览器的资源管理和 Google Lens 专用资料目录。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import unquote, urlsplit
import asyncio
import logging
import shutil

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

_PROFILE_MARKER = ".maibot-lens-owner"
_LOGIN_MARKER = ".maibot-lens-login"
_PROFILE_SIGNATURE = b"google_search_plugin/lens/v1\n"
_CLOSE_TIMEOUT = 3.0
_LATE_HANDLE_TIMEOUT = 5.0
_DRAIN_TIMEOUT = 10.0
LAUNCH_ARGS = [
    "--disk-cache-size=33554432",
    "--media-cache-size=1048576",
    "--disable-background-networking",
    "--disable-component-update",
]


def default_profile_path(plugin_dir: Path, data_dir: Path | None) -> Path:
    """已在用的资料目录继续原地使用，不搬动或复制用户登录信息。"""
    legacy = plugin_dir / ".google_lens_profile"
    if data_dir is None or legacy.is_dir():
        return legacy
    return data_dir / legacy.name


def authenticated_profile(path: Path) -> bool:
    marker = path / _LOGIN_MARKER
    return marker.is_file() and not marker.is_symlink()


def remember_login(path: Path, default: Path | None) -> None:
    """仅记录用户已在插件专用目录完成登录，不在标记中写入任何账号信息。"""
    if _is_default_profile(path, default) and (path / _PROFILE_MARKER).is_file():
        try:
            (path / _LOGIN_MARKER).open("xb").close()
        except FileExistsError:
            pass


def _is_default_profile(path: Path, default: Path | None) -> bool:
    # 自定义目录、符号链接和 Windows 目录联接均不作为删除目标。
    return (
        default is not None
        and path.absolute() == default.absolute()
        and not path.is_symlink()
        and path.resolve() == default.parent.resolve() / default.name
    )


def prepare_profile_dir(path: Path, default: Path | None) -> None:
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        if not path.is_dir():
            raise
        return
    if _is_default_profile(path, default):
        with (path / _PROFILE_MARKER).open("xb") as marker:
            marker.write(_PROFILE_SIGNATURE)


def remove_owned_profile(path: Path, default: Path | None) -> bool:
    if not _is_default_profile(path, default):
        return False
    marker = path / _PROFILE_MARKER
    if not marker.is_file() or marker.is_symlink():
        return False
    with marker.open("rb") as source:
        if source.read(len(_PROFILE_SIGNATURE) + 1) != _PROFILE_SIGNATURE:
            return False
    shutil.rmtree(path)
    return True


def candidate_channels(channel: str) -> list[str | None]:
    if channel == "chromium":
        return [None]
    if channel in {"chrome", "msedge"}:
        return [channel, None]
    return ["chrome", "msedge", None]


def browser_proxy(proxy: str) -> dict[str, str]:
    """Playwright 要求将代理认证信息与服务器地址分开。"""
    parsed = urlsplit(proxy.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.path not in {"", "/"}:
        raise ValueError("请填写有效的 HTTP 或 HTTPS 代理地址")
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    port = f":{parsed.port}" if parsed.port else ""
    result = {"server": f"{parsed.scheme}://{host}{port}"}
    if parsed.username is not None:
        result["username"] = unquote(parsed.username)
        result["password"] = unquote(parsed.password or "")
    return result


def missing_browser(exc: Exception) -> bool:
    message = str(exc).lower()
    return isinstance(exc, FileNotFoundError) or any(
        hint in message for hint in ("executable doesn't exist", "executable not found", "distribution", "not installed")
    )


async def finish_cleanup(task: asyncio.Task[_T]) -> _T:
    """清理有自己的时限；收到取消时仍需等到清理结束，再把取消传回去。"""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


def _consume(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


async def bounded_call(call: Coroutine[Any, Any, _T], seconds: float) -> _T:
    """驱动可能吞掉取消，超时后不再阻塞其他句柄的清理。"""
    task = asyncio.create_task(call)
    try:
        if not (await asyncio.wait({task}, timeout=seconds))[0]:
            raise TimeoutError
        return task.result()
    finally:
        if not task.done():
            task.cancel()
        task.add_done_callback(_consume)


async def drain_cleanups(cleanups: set[asyncio.Task[None]]) -> None:
    """等候晚到的启动句柄，整个集合共用一个截止时间。"""
    if not cleanups:
        return
    done, pending = await asyncio.wait(tuple(cleanups), timeout=_DRAIN_TIMEOUT)
    for task in done:
        _consume(task)
    if pending:
        logger.warning("Lens 仍有 %d 个浏览器清理任务未退出", len(pending))
        for task in pending:
            task.cancel()
            task.add_done_callback(_consume)


async def close_handle(handle: Any, method: str = "close") -> bool:
    if handle is None:
        return True
    try:
        await bounded_call(getattr(handle, method)(), _CLOSE_TIMEOUT)
    except Exception as exc:  # noqa: BLE001 - 继续尝试其他独立句柄的清理。
        logger.debug("关闭浏览器资源 %s 失败：%s", method, type(exc).__name__)
        return False
    return True


async def close_handles(context: Any, browser: Any, driver: Any) -> None:
    async def close() -> None:
        await close_handle(context)
        await close_handle(browser)
        await close_handle(driver, "stop")

    if context is not None or browser is not None or driver is not None:
        await finish_cleanup(asyncio.create_task(close()))


async def acquire(
    create: Coroutine[Any, Any, _T],
    dispose: Callable[[_T], Awaitable[Any]],
    cleanups: set[asyncio.Task[None]],
) -> _T:
    """调用方被取消时，单独回收 Playwright 尚未交回的句柄。"""
    task = asyncio.create_task(create)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        async def reap() -> None:
            try:
                handle = await asyncio.wait_for(task, timeout=_LATE_HANDLE_TIMEOUT)
                await dispose(handle)
            except Exception as exc:  # noqa: BLE001 - 后台回收任务没有外部等待者。
                logger.debug("清理已取消的浏览器启动：%s", type(exc).__name__)

        cleanup = asyncio.create_task(reap())
        cleanups.add(cleanup)
        cleanup.add_done_callback(cleanups.discard)
        raise


@dataclass(slots=True)
class BrowserSession:
    context: Any
    browser: Any
    driver: Any
    channel: str | None

    async def close(self) -> None:
        await close_handles(self.context, self.browser, self.driver)


async def launch_session(
    start_driver: Callable[[], Awaitable[Any]],
    *,
    channels: list[str | None],
    profile_dir: str,
    language: str,
    proxy: str | None,
    headless: bool,
) -> BrowserSession:
    """只有启动完全成功，浏览器和驱动的所有权才转移给调用方。"""
    driver = await start_driver()
    try:
        options = {"locale": language, "viewport": {"width": 1280, "height": 800}}
        for channel in channels:
            launch: dict[str, Any] = {"headless": headless, "args": LAUNCH_ARGS, "timeout": 12000}
            if proxy:
                launch["proxy"] = browser_proxy(proxy)
            if channel:
                launch["channel"] = channel

            browser = None
            try:
                if profile_dir:
                    context = await driver.chromium.launch_persistent_context(
                        user_data_dir=profile_dir, **options, **launch
                    )
                else:
                    browser = await driver.chromium.launch(**launch)
                    context = await browser.new_context(**options, accept_downloads=False)
            except asyncio.CancelledError:
                await close_handles(None, browser, None)
                raise
            except Exception as exc:
                await close_handles(None, browser, None)
                # 路径占用、代理错误和缺少图形环境时，换浏览器也无法解决问题。
                if channel == channels[-1] or (browser is None and not missing_browser(exc)):
                    raise
                logger.debug("启动浏览器 %s 失败，尝试下一个通道：%s", channel, type(exc).__name__)
                continue
            return BrowserSession(context, browser, driver, channel)
        raise RuntimeError("没有可用的浏览器内核")
    except BaseException:
        await close_handles(None, None, driver)
        raise
