"""Google Lens 持久化浏览器登录辅助脚本。

桌面端（Windows / macOS / Linux GUI）首次启用 Google Lens 以图搜图前，可运行一次本脚本:

    python tools/google_lens_login.py

脚本会读取插件目录的 ``config.toml``（代理与持久化目录配置），以有头模式打开浏览器
访问 https://www.google.com/。手动登录你的 Google 账号并确认搜索页正常后，直接关闭
浏览器窗口或在终端按回车，登录态会自动保存在持久化目录中供插件长期复用。

无桌面环境的 Docker / Linux 服务器可直接跳过本脚本，在 ``config.toml`` 的
``[reverse_image].google_lens_cookies`` 中填写 google.com Cookie 即可。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
import argparse
import asyncio
import sys
import tomllib

_PLUGIN_DIR = Path(__file__).resolve().parent.parent
if __package__:
    from ._bootstrap import bootstrap_plugin
else:
    from _bootstrap import bootstrap_plugin

bootstrap_plugin()

from plugins.google_search_plugin.search_engines.reverse_image.browser_runtime import (
    candidate_channels,
    default_profile_path,
    launch_session,
    prepare_profile_dir,
    remember_login,
)
from plugins.google_search_plugin.search_engines.reverse_image.google_lens_auth import (
    headed_launch_error,
    wait_for_login,
)

_DEFAULT_PROFILE_DIR = default_profile_path(
    _PLUGIN_DIR,
    _PLUGIN_DIR.parents[1] / "data" / "plugins" / "xxxxx7258.google-search-plugin"
    if _PLUGIN_DIR.parent.name == "plugins" else None,
)


def _load_plugin_config(config_path: Path) -> tuple[str, str, str]:
    """从 config.toml 读取 (proxy, profile_dir, browser_channel)。"""
    if not config_path.exists():
        return "", str(_DEFAULT_PROFILE_DIR), "auto"
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    proxy = str((data.get("search_backend") or {}).get("proxy") or "").strip()
    ri = data.get("reverse_image") or {}
    profile_dir = str(ri.get("google_lens_profile_dir") or "").strip() or str(_DEFAULT_PROFILE_DIR)
    channel = str(ri.get("google_lens_browser_channel") or "auto").strip().lower()
    return proxy, str(Path(profile_dir).expanduser()), channel


async def _watch_enter(done: asyncio.Event) -> None:
    """保持浏览器事件循环运行，用户直接关窗时不阻塞在 input()。"""
    if sys.stdin is None or not sys.stdin.isatty():
        return
    if sys.platform == "win32":
        import msvcrt

        while not done.is_set():
            if msvcrt.kbhit() and msvcrt.getwch() in ("\r", "\n"):
                done.set()
                break
            await asyncio.sleep(0.1)
        return

    loop = asyncio.get_running_loop()
    fd = sys.stdin.fileno()
    loop.add_reader(fd, done.set)
    try:
        await done.wait()
    finally:
        loop.remove_reader(fd)


async def _login(
    start_driver: Callable[[], Awaitable[Any]], profile_dir: str, proxy: str, channel: str,
) -> bool:
    session = await launch_session(
        start_driver, channels=candidate_channels(channel), profile_dir=profile_dir, language="zh-CN",
        proxy=proxy or None, headless=False,
    )
    done = asyncio.Event()
    keyboard = None

    def ready() -> None:
        nonlocal keyboard
        print("请在浏览器中登录 Google，完成后关闭窗口或在终端按 Enter 保存。")
        keyboard = asyncio.create_task(_watch_enter(done))

    try:
        print(f"已启动浏览器: {session.channel or 'playwright-chromium'}")
        return await wait_for_login(session.context, "zh-CN", done, ready, lambda: None)
    finally:
        done.set()
        if keyboard:
            keyboard.cancel()
            await asyncio.gather(keyboard, return_exceptions=True)
        await session.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="打开持久化浏览器登录 Google 账号，供 Google Lens 以图搜图复用")
    parser.add_argument("--config", default=str(_PLUGIN_DIR / "config.toml"), help="插件 config.toml 路径")
    parser.add_argument("--proxy", default="", help="覆盖代理地址，例如 http://127.0.0.1:7890")
    parser.add_argument("--profile-dir", default="", help="覆盖持久化浏览器目录")
    parser.add_argument(
        "--channel",
        default="",
        choices=("", "auto", "chrome", "msedge", "chromium"),
        help="覆盖浏览器内核（auto/chrome/msedge/chromium）",
    )
    args = parser.parse_args()

    cfg_proxy, cfg_profile, cfg_channel = _load_plugin_config(Path(args.config))
    proxy = (args.proxy or cfg_proxy).strip()
    profile_dir = str(Path(args.profile_dir or cfg_profile).expanduser())
    channel = (args.channel or cfg_channel or "auto").strip().lower()

    try:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import async_playwright
    except ImportError:
        print("错误：当前 Python 环境未安装 playwright，请使用 MaiBot 的虚拟环境运行本脚本。", file=sys.stderr)
        return 1

    print(f"持久化目录: {profile_dir}")
    print("代理：已配置" if proxy else "代理：未启用")
    print(f"浏览器内核: {channel}")

    try:
        prepare_profile_dir(Path(profile_dir), _DEFAULT_PROFILE_DIR)
        logged_in = asyncio.run(_login(async_playwright().start, profile_dir, proxy, channel))
        if logged_in:
            remember_login(Path(profile_dir), _DEFAULT_PROFILE_DIR)
    except (PlaywrightError, OSError, ValueError) as exc:
        print(headed_launch_error(exc), file=sys.stderr)
        return 1
    print("已保存 Google 登录状态。" if logged_in else "登录窗口已关闭，未确认 Google 登录状态。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
