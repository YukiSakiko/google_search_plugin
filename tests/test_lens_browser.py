import asyncio
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from plugins.google_search_plugin.search_engines.reverse_image import browser_runtime as runtime
from plugins.google_search_plugin.search_engines.reverse_image.google_lens import GoogleLensReverseEngine

_PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)


def context_stub():
    return MagicMock(
        close=AsyncMock(), add_cookies=AsyncMock(), route=AsyncMock(),
        new_page=AsyncMock(), pages=[],
    )


class LensBrowserTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_page_creation_sweeps_even_if_browser_never_returned_handle(self):
        lens = GoogleLensReverseEngine()
        orphan = SimpleNamespace(close=AsyncMock())
        lens._context = ctx = context_stub()
        started = asyncio.Event()

        async def create_page():
            ctx.pages.append(orphan)
            started.set()
            await asyncio.Future()

        ctx.new_page = create_page
        with (
            patch.object(lens, "_upload_for_vsrid_url", return_value=("https://www.google.com/search", "")),
            patch.object(runtime, "_LATE_HANDLE_TIMEOUT", 0.05),
        ):
            search = asyncio.create_task(lens.search(image_bytes=_PNG))
            await asyncio.wait_for(started.wait(), 1)
            search.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(search, 1)
            await asyncio.wait_for(lens.aclose(), 1)
        orphan.close.assert_awaited_once()
        ctx.close.assert_awaited_once()

    async def test_cleanup_deadline_is_shared_even_if_cancellation_is_ignored(self):
        release = asyncio.Event()

        async def ignore_cancel():
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await release.wait()

        lens = GoogleLensReverseEngine()
        lens._context = SimpleNamespace(close=ignore_cancel)
        lens._playwright = driver = SimpleNamespace(stop=AsyncMock())
        tasks = {asyncio.create_task(ignore_cancel()) for _ in range(3)}
        lens._driver_cleanups.update(tasks)
        try:
            with (
                patch.object(runtime, "_CLOSE_TIMEOUT", 0.03),
                patch.object(runtime, "_DRAIN_TIMEOUT", 0.05),
                self.assertLogs(runtime.logger, level="WARNING"),
            ):
                await asyncio.wait_for(lens.aclose(), 0.5)
            driver.stop.assert_awaited_once()
            self.assertFalse(lens._lock.locked())
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_broken_context_is_closed_before_trying_next_channel(self):
        lens = GoogleLensReverseEngine()
        broken = MagicMock(close=AsyncMock(), new_context=AsyncMock(side_effect=RuntimeError("context failed")))
        ready = MagicMock(close=AsyncMock(), new_context=AsyncMock(return_value=context_stub()))

        async def launch(**kwargs):
            if kwargs["channel"] == "chrome":
                return broken
            broken.close.assert_awaited_once()
            return ready

        driver = SimpleNamespace(chromium=SimpleNamespace(launch=launch), stop=AsyncMock())
        with patch.object(lens, "_start_driver", return_value=driver):
            await lens._ensure_context()
            self.assertEqual(lens._resolved_channel, "msedge")
            await lens.aclose()
        broken.close.assert_awaited_once()
        ready.close.assert_awaited_once()
        driver.stop.assert_awaited_once()

    async def test_locked_profile_does_not_retry_other_channels(self):
        with tempfile.TemporaryDirectory() as profile:
            lens = GoogleLensReverseEngine(profile_dir=profile)
            launch = AsyncMock(side_effect=RuntimeError("SingletonLock"))
            driver = SimpleNamespace(chromium=SimpleNamespace(launch_persistent_context=launch), stop=AsyncMock())
            with patch.object(lens, "_start_driver", return_value=driver), self.assertRaises(RuntimeError):
                await lens._ensure_context()
            launch.assert_awaited_once()
            driver.stop.assert_awaited_once()

    async def test_cancelled_persistent_launch_closes_its_own_late_context(self):
        with tempfile.TemporaryDirectory() as profile:
            lens = GoogleLensReverseEngine(profile_dir=profile)
            ctx = context_stub()
            started = asyncio.Event()
            ready = asyncio.Event()

            async def launch(**kwargs):
                started.set()
                await ready.wait()
                return ctx

            driver = SimpleNamespace(chromium=SimpleNamespace(launch_persistent_context=launch), stop=AsyncMock())
            with patch.object(lens, "_start_driver", return_value=driver):
                pending = asyncio.create_task(lens.search(image_bytes=_PNG))
                await asyncio.wait_for(started.wait(), 2)
                pending.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(pending, 1)
                ready.set()
                await asyncio.wait_for(lens.aclose(), 1)
            ctx.close.assert_awaited_once()
            driver.stop.assert_awaited_once()
            self.assertFalse(lens._driver_cleanups)

    async def test_cancelled_page_creation_closes_the_late_page(self):
        lens = GoogleLensReverseEngine()
        page = SimpleNamespace(close=AsyncMock())
        started = asyncio.Event()
        ready = asyncio.Event()

        async def create_page():
            started.set()
            await ready.wait()
            return page

        lens._context = ctx = context_stub()
        ctx.new_page = create_page
        with patch.object(lens, "_upload_for_vsrid_url", return_value=("https://www.google.com/search", "")):
            pending = asyncio.create_task(lens.search(image_bytes=_PNG))
            await asyncio.wait_for(started.wait(), 1)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(pending, 1)
            ready.set()
            await asyncio.wait_for(lens.aclose(), 1)
        page.close.assert_awaited_once()

    async def test_repeated_cancellation_and_stalled_close_do_not_skip_driver_stop(self):
        started = asyncio.Event()

        async def hang():
            started.set()
            await asyncio.Future()

        driver = SimpleNamespace(stop=AsyncMock())
        with patch.object(runtime, "_CLOSE_TIMEOUT", 0.03):
            close = asyncio.create_task(runtime.close_handles(SimpleNamespace(close=hang), None, driver))
            await started.wait()
            close.cancel()
            await asyncio.sleep(0)
            close.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(close, 1)
        driver.stop.assert_awaited_once()

    async def test_idle_timer_releases_context_and_driver(self):
        lens = GoogleLensReverseEngine(idle_close_seconds=0.02)
        lens._context = context_stub()
        stopped = asyncio.Event()
        lens._playwright = SimpleNamespace(stop=AsyncMock(side_effect=stopped.set))
        with patch.object(lens, "_upload_for_vsrid_url", return_value=("", "failed")):
            await lens.search(image_bytes=_PNG)
        self.assertIsNotNone(lens._context)
        await asyncio.wait_for(stopped.wait(), 1)
        self.assertIsNone(lens._context)
        await lens.aclose()
