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

import argparse
import sys
import tomllib
from pathlib import Path

_PLUGIN_DIR = Path(__file__).resolve().parent.parent
if __package__:
    from ._bootstrap import bootstrap_plugin
else:
    from _bootstrap import bootstrap_plugin

bootstrap_plugin()

from plugins.google_search_plugin.search_engines.reverse_image.browser_runtime import (
    LAUNCH_ARGS,
    browser_proxy,
    candidate_channels,
    default_profile_path,
    missing_browser,
    prepare_profile_dir,
    remember_login,
)
from plugins.google_search_plugin.search_engines.reverse_image.google_lens_auth import (
    has_auth_cookie,
    headed_launch_error,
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
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("错误：当前 Python 环境未安装 playwright，请使用 MaiBot 的虚拟环境运行本脚本。", file=sys.stderr)
        return 1

    prepare_profile_dir(Path(profile_dir), _DEFAULT_PROFILE_DIR)
    print(f"持久化目录: {profile_dir}")
    print("代理：已配置" if proxy else "代理：未启用")
    print(f"浏览器内核: {channel}")

    candidates = candidate_channels(channel)

    with sync_playwright() as p:
        context = None
        last_err = None
        for ch in candidates:
            kwargs: dict = {
                "headless": False,
                "locale": "zh-CN",
                "viewport": {"width": 1280, "height": 800},
                "args": LAUNCH_ARGS,
            }
            if proxy:
                kwargs["proxy"] = browser_proxy(proxy)
            if ch:
                kwargs["channel"] = ch
            try:
                context = p.chromium.launch_persistent_context(user_data_dir=profile_dir, **kwargs)
                print(f"已启动浏览器: {ch or 'playwright-chromium'}")
                break
            except (PlaywrightError, OSError) as exc:
                last_err = exc
                if not missing_browser(exc):
                    break
        if context is None:
            print(headed_launch_error(last_err or RuntimeError()), file=sys.stderr)
            return 1

        logged_in = False

        def check_login(*_):
            nonlocal logged_in
            try:
                logged_in = has_auth_cookie(context.cookies("https://www.google.com"))
            except PlaywrightError:
                pass

        try:
            page = context.pages[0] if context.pages else context.new_page()
            page.on("framenavigated", check_login)
            page.goto("https://www.google.com/?hl=zh-CN", wait_until="domcontentloaded")
            print("\n请在弹出的浏览器窗口中登录 Google 账号，完成后在终端按 Enter 键保存。")
            try:
                input()
            except EOFError:
                pass
            check_login()
        except PlaywrightError as exc:
            print(f"登录页面无法访问或窗口已关闭：{type(exc).__name__}", file=sys.stderr)
        finally:
            try:
                context.close()
            except PlaywrightError:
                pass
        if logged_in:
            remember_login(Path(profile_dir), _DEFAULT_PROFILE_DIR)

    print("浏览器窗口已关闭。下次识图将复用此目录，是否已登录取决于窗口中的实际操作。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
