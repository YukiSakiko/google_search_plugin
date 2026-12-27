"""Google Lens 的 WebUI 登录控件。"""

from typing import ClassVar

from maibot_sdk import ConfigWidget, ConfigWidgetState


class LensWidgets:
    config_widgets: ClassVar[list[ConfigWidget]] = [
        ConfigWidget(id="google_lens_status", kind="status", label="Google Lens 登录状态"),
        ConfigWidget(
            id="google_lens_login_start",
            kind="action",
            label="打开浏览器登录 Google",
            confirmation="将在运行 MaiBot 的本机弹出浏览器窗口供登录 Google 账号（无桌面环境的服务器请改填 Cookie），是否继续？",
        ),
        ConfigWidget(
            id="google_lens_login_finish",
            kind="action",
            label="完成并保存登录态",
        ),
        ConfigWidget(
            id="google_lens_login_reset",
            kind="action",
            label="清除本地登录态 / 重置冷却",
            confirmation="将清除插件自己创建的默认浏览器资料并重置冷却时间。自定义目录和旧目录不会删除。是否继续？",
        ),
    ]

    async def get_config_widget_state(self) -> dict[str, ConfigWidgetState]:
        """向 WebUI 配置页上报 Google Lens 实时登录状态与可用按钮。"""
        cfg = self._effective_config()
        lens_enabled = bool(cfg.reverse_image.enabled and cfg.reverse_image.google_lens_enabled)
        if not lens_enabled:
            return {
                "google_lens_status": ConfigWidgetState(
                    text="Google Lens 未启用。请先开启「以图搜图」和「启用 Google Lens」。",
                    tone="neutral",
                ),
                "google_lens_login_start": ConfigWidgetState(disabled=True),
                "google_lens_login_finish": ConfigWidgetState(visible=False, disabled=True),
                "google_lens_login_reset": ConfigWidgetState(disabled=True),
            }

        if self._runtime is None:
            return {
                "google_lens_status": ConfigWidgetState(text="以图搜图组件尚未就绪", tone="warning"),
                "google_lens_login_start": ConfigWidgetState(disabled=True),
                "google_lens_login_finish": ConfigWidgetState(visible=False, disabled=True),
                "google_lens_login_reset": ConfigWidgetState(disabled=True),
            }

        async with self._use_runtime(browser=True) as runtime:
            lens = await runtime.reverse.get_lens()
            snap = await runtime.workers.run(lens.get_login_snapshot)
        state = snap["state"]
        active = bool(snap["active"])
        cooldown = int(snap["cooldown_remaining"])
        has_cookies = bool(snap["has_cookies_config"]) and snap.get("auth_mode", "cookies") == "cookies"
        has_profile = bool(snap["has_saved_profile"])
        profile_dir = str(snap["profile_dir"] or "")

        if active:
            status_text = (
                snap["message"] or "浏览器登录窗口运行中，请登录 Google 账号后关闭窗口或点击「完成并保存登录态」。"
            )
            tone = "warning"
        elif state == "error":
            status_text = snap["message"] or "启动登录窗口失败，请检查日志或改填 Cookie。"
            tone = "error"
        elif cooldown > 0:
            status_text = (
                f"当前处于风控冷却期（剩余 {cooldown} 秒），期间自动降级到 Yandex / Bing，"
                "可重新登录 Google 账号或点击清除/重置。"
            )
            tone = "warning"
        elif state == "logged_in" and snap["message"]:
            status_text = snap["message"]
            tone = "success"
        elif has_cookies:
            status_text = snap["message"] or "已填写 Google 登录信息，尚未验证账号状态。"
            tone = "neutral"
        elif has_profile:
            status_text = snap["message"] or f"已找到本地浏览器资料，尚未确认账号登录状态：{profile_dir}"
            tone = "neutral"
        else:
            status_text = (
                snap["message"]
                or "尚未登录本地 Google 账号（未登录时可能触发验证码并自动降级至 Yandex / Bing），"
                "桌面端可直接点击下方「打开浏览器登录 Google」。"
            )
            tone = "neutral"

        return {
            "google_lens_status": ConfigWidgetState(text=status_text, tone=tone),
            "google_lens_login_start": ConfigWidgetState(disabled=active),
            "google_lens_login_finish": ConfigWidgetState(visible=active, disabled=(state == "saving")),
            "google_lens_login_reset": ConfigWidgetState(
                disabled=active or (not has_profile and cooldown == 0 and state != "error")
            ),
        }

    async def on_config_widget_action(self, action_id: str) -> None:
        async with self._use_runtime(browser=True) as runtime:
            if not (runtime.config.reverse_image.enabled and runtime.config.reverse_image.google_lens_enabled):
                raise RuntimeError("请先开启以图搜图和 Google Lens")
            pipeline = runtime.reverse
            lens = await pipeline.get_lens()
            if action_id == "google_lens_login_start":
                await lens.start_interactive_login()
            elif action_id == "google_lens_login_finish":
                await lens.finish_interactive_login()
            elif action_id == "google_lens_login_reset":
                await lens.reset_login_state()
            else:
                raise ValueError("未知配置页操作")
            pipeline.clear_cache()
