from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import asyncio
import tempfile
import time
import unittest

from plugins.google_search_plugin.pipelines.reverse_image_pipeline import _resolve_profile_dir
from plugins.google_search_plugin.search_engines.reverse_image import browser_runtime, google_lens
from plugins.google_search_plugin.search_engines.reverse_image.browser_runtime import BrowserSession
from plugins.google_search_plugin.tools import google_lens_login


class LensLoginTests(unittest.IsolatedAsyncioTestCase):
    async def test_cli_window_close_ends_input_wait_and_cleans_browser(self):
        listeners = {}
        signed_in = asyncio.Event()
        keyboard_stopped = asyncio.Event()

        async def cookies(url):
            signed_in.set()
            return [{"name": "SID"}]

        async def keyboard(done):
            try:
                await signed_in.wait()
                listeners["close"]()
                await asyncio.Future()
            finally:
                keyboard_stopped.set()

        page = SimpleNamespace(goto=AsyncMock(), on=listeners.__setitem__)
        ctx = SimpleNamespace(on=listeners.__setitem__, pages=[page], cookies=cookies, close=AsyncMock())
        session = BrowserSession(ctx, None, SimpleNamespace(stop=AsyncMock()), "chrome")
        with (
            patch.object(google_lens_login, "launch_session", return_value=session) as launch,
            patch.object(google_lens_login, "_watch_enter", side_effect=keyboard),
            patch("builtins.print"),
        ):
            logged_in = await asyncio.wait_for(google_lens_login._login(AsyncMock(), "isolated", "", "auto"), 1)
        self.assertTrue(logged_in)
        self.assertFalse(launch.await_args.kwargs["headless"])
        self.assertTrue(keyboard_stopped.is_set())
        ctx.close.assert_awaited_once()
        session.driver.stop.assert_awaited_once()

    def test_existing_profile_is_reused_but_new_profile_lives_in_data_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            plugin = Path(tmp) / "plugin"
            data = Path(tmp) / "data"
            profile = browser_runtime.default_profile_path(plugin, data)
            self.assertEqual(profile.parent, data)
            self.assertEqual(_resolve_profile_dir("", "SID=fixture", profile), "")
            browser_runtime.prepare_profile_dir(profile, profile)
            browser_runtime.remember_login(profile, profile)
            self.assertEqual(_resolve_profile_dir("", "SID=fixture", profile), str(profile))
            legacy = plugin / ".google_lens_profile"
            legacy.mkdir(parents=True)
            self.assertEqual(browser_runtime.default_profile_path(plugin, data), legacy)
            self.assertTrue(profile.is_dir())

    async def test_navigation_captures_login_before_window_close_and_suppresses_stale_cookie(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = str(Path(tmp) / "profile")
            lens = google_lens.GoogleLensReverseEngine(default_profile_dir=profile, cookies="SID=old")
            self.assertEqual(lens.auth_mode, "cookies")
            lens._captcha_cooldown_until = time.monotonic() + 300
            events = {}
            observed = asyncio.Event()
            signed_in = False
            closed = False

            async def cookies(url):
                if closed:
                    raise RuntimeError("TargetClosedError")
                if signed_in:
                    observed.set()
                    return [{"name": "SID"}]
                return []

            page = SimpleNamespace(goto=AsyncMock(), on=events.__setitem__)
            context = SimpleNamespace(on=events.__setitem__, pages=[page], cookies=cookies, close=AsyncMock())
            session = BrowserSession(context, None, SimpleNamespace(stop=AsyncMock()), "chrome")
            with patch.object(lens, "_open_browser", return_value=session):
                await lens.start_interactive_login()
                self.assertTrue(lens.is_login_active())
                task = lens._login_task
                signed_in = True
                events["framenavigated"]()
                await asyncio.wait_for(observed.wait(), 1)
                closed = True
                events["close"]()
                await asyncio.wait_for(task, 1)
            self.assertEqual(lens.get_login_snapshot()["state"], "logged_in")
            self.assertEqual(lens.cooldown_remaining_seconds(), 0)
            self.assertIsNone(lens._login_task)
            self.assertIsNone(lens._login_started_event)
            self.assertIsNone(lens._login_done_event)
            self.assertEqual(lens.auth_mode, "profile")
            lens._context = MagicMock(add_cookies=AsyncMock(), close=AsyncMock())
            await lens._inject_cookies_once()
            lens._context.add_cookies.assert_not_awaited()
            await lens.aclose()

    async def test_ephemeral_session_only_injects_explicit_cookies_once(self):
        lens = google_lens.GoogleLensReverseEngine(cookies="SID=fixture")
        lens._context = MagicMock(add_cookies=AsyncMock(), close=AsyncMock())
        await lens._inject_cookies_once()
        await lens._inject_cookies_once()
        lens._context.add_cookies.assert_awaited_once()
        self.assertEqual([c["name"] for c in lens._context.add_cookies.await_args.args[0]], ["SID"])
        await lens.aclose()

    async def test_stalled_login_is_cancelled_and_window_closed(self):
        context = SimpleNamespace(close=AsyncMock())
        session = BrowserSession(context, None, SimpleNamespace(stop=AsyncMock()), "chrome")
        lens = google_lens.GoogleLensReverseEngine(default_profile_dir="unused")

        async def hang(ctx, lang, done, ready, saving):
            ready()
            await asyncio.Future()

        with (
            patch.object(lens, "_open_browser", return_value=session),
            patch.object(google_lens, "wait_for_login", side_effect=hang),
            patch.object(google_lens, "_LOGIN_FINISH_TIMEOUT", 0.02),
        ):
            await lens.start_interactive_login()
            await asyncio.wait_for(lens.finish_interactive_login(), 1)
        context.close.assert_awaited_once()
        session.driver.stop.assert_awaited_once()
        self.assertFalse(lens.is_login_active())

    async def test_reset_failure_is_visible_even_after_cancellation(self):
        lens = google_lens.GoogleLensReverseEngine(default_profile_dir=".")
        started = asyncio.Event()
        finish = asyncio.Event()

        async def run(fn, *args):
            if fn == lens._remove_owned_profile:
                started.set()
                await finish.wait()
                raise PermissionError("private data")
            return True

        with patch.object(asyncio, "to_thread", side_effect=run):
            task = asyncio.create_task(lens.reset_login_state())
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            finish.set()
            with self.assertRaises(PermissionError):
                await task
        snapshot = lens.get_login_snapshot()
        self.assertEqual(snapshot["state"], "error")
        self.assertNotIn("private data", snapshot["message"])

    def test_cooldown_rounds_up_subsecond_remain(self):
        lens = google_lens.GoogleLensReverseEngine()
        lens._captcha_cooldown_until = time.monotonic() + 0.3
        self.assertEqual(lens.cooldown_remaining_seconds(), 1)
        self.assertIn("1s", lens._unavailable().error)

    def test_login_failure_does_not_disclose_proxy(self):
        error = RuntimeError("http://name:secret@host")
        self.assertNotIn("secret", google_lens.GoogleLensReverseEngine._format_headed_launch_error(error))
