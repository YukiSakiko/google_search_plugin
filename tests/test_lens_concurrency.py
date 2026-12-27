from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit
import asyncio
import tempfile
import unittest

from plugins.google_search_plugin.search_engines.reverse_image.browser_runtime import missing_browser
from plugins.google_search_plugin.search_engines.reverse_image.google_lens import (
    GoogleLensReverseEngine,
    _filter_resources,
)

_PNG = b"\x89PNG\r\n\x1a\n" + bytes(32)


class LensConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_browser_rejects_login_and_late_challenge_before_reusing_tab(self):
        try:
            from playwright.async_api import Error as PlaywrightError
        except ImportError:
            self.skipTest("未安装 Playwright")
        with tempfile.TemporaryDirectory() as root:
            lens = GoogleLensReverseEngine(profile_dir=root, overview_wait_seconds=3)
            try:
                try:
                    ctx = await lens._ensure_context()
                except PlaywrightError as exc:
                    if missing_browser(exc):
                        self.skipTest("未安装可用的 Chromium 浏览器")
                    raise

                async def login(route):
                    await route.fulfill(content_type="text/html", body="Login")

                async def challenge(route):
                    await route.fulfill(
                        content_type="text/html",
                        body=(
                            '<a href="https://example.org/irrelevant">错误来源</a>'
                            "<script>setTimeout(() => { const form = document.createElement('form');"
                            "form.id = 'captcha-form'; document.body.append(form) }, 120);</script>"
                        ),
                    )

                await ctx.route("https://accounts.google.com/**", login)
                await ctx.route("https://lens-test.invalid/**", challenge)
                with patch.object(lens, "_upload_for_vsrid_url", side_effect=[
                    ("https://accounts.google.com/login", ""), ("https://lens-test.invalid/search", ""),
                ]) as upload:
                    first = await lens.search(image_bytes=_PNG)
                    self.assertIn("登录", first.error)
                    self.assertFalse(first.has_useful_data)
                    second = await lens.search(image_bytes=_PNG)
                    self.assertTrue(second.captcha_triggered)
                    self.assertFalse(second.has_useful_data)
                    self.assertIsNone(lens._context)
                    self.assertTrue((await lens.search(image_bytes=_PNG)).captcha_triggered)
                    self.assertEqual(upload.await_count, 2)
            finally:
                await lens.aclose()

    async def test_parallel_tabs_reuse_one_browser_then_retire_when_idle(self):
        try:
            from playwright.async_api import Error as PlaywrightError
        except ImportError:
            self.skipTest("未安装 Playwright")
        with tempfile.TemporaryDirectory() as root:
            lens = GoogleLensReverseEngine(profile_dir=root, idle_close_seconds=0.1, overview_wait_seconds=0)
            try:
                try:
                    context = await lens._ensure_context()
                except PlaywrightError as exc:
                    if missing_browser(exc):
                        self.skipTest("未安装可用的 Chromium 浏览器")
                    raise
                initial_pages = len(context.pages)
                closed = asyncio.Event()
                context.on("close", lambda *_: closed.set())
                arrived = set()
                started = asyncio.Event()
                release = asyncio.Event()

                async def respond(route):
                    number = parse_qs(urlsplit(route.request.url).query)["n"][0]
                    arrived.add(number)
                    if len(arrived) == 3:
                        started.set()
                    await release.wait()
                    await route.fulfill(
                        content_type="text/html",
                        body=f'<a href="https://example.org/sample-{number}">Source {number}</a>',
                    )

                async def upload(ctx, data):
                    self.assertIs(context, ctx)
                    return f"https://lens-test.invalid/search?n={data[-1]}", ""

                await context.route("https://lens-test.invalid/**", respond)
                with patch.object(lens, "_upload_for_vsrid_url", side_effect=upload):
                    searches = [asyncio.create_task(lens.search(image_bytes=_PNG + bytes([n]))) for n in range(4)]
                    try:
                        await asyncio.wait_for(started.wait(), 8)
                        self.assertEqual(len(context.pages), initial_pages + 3)
                        tabs = set(context.pages)
                        self.assertEqual(lens._active, 3)
                        await lens.start_interactive_login()
                        self.assertFalse(lens.is_login_active())
                        self.assertIs(lens._context, context)
                    finally:
                        release.set()
                        results = await asyncio.wait_for(asyncio.gather(*searches), 12)
                self.assertEqual([item.matches[0].title for item in results], [f"Source {n}" for n in range(4)])
                self.assertEqual(set(context.pages), tabs)
                self.assertEqual(len(lens._blank_pages), 3)
                self.assertTrue(all(page.url == "about:blank" for page in lens._blank_pages))
                await asyncio.wait_for(closed.wait(), 5)
                self.assertFalse(lens._blank_pages)
                self.assertIsNone(lens._context)
            finally:
                await lens.aclose()

    async def test_stage_one_challenges_skip_navigation_and_release_browser(self):
        for status, loc in ((403, ""), (429, ""), (303, "https://www.google.com/sorry/index")):
            with self.subTest(status=status):
                response = SimpleNamespace(status=status, headers={"location": loc}, dispose=AsyncMock())
                context = SimpleNamespace(
                    request=SimpleNamespace(post=AsyncMock(return_value=response)), new_page=AsyncMock(), close=AsyncMock()
                )
                lens = GoogleLensReverseEngine()
                lens._context = context
                for _ in range(2):
                    result = await lens.search(image_bytes=_PNG)
                    self.assertTrue(result.captcha_triggered)
                context.request.post.assert_awaited_once()
                context.new_page.assert_not_awaited()
                response.dispose.assert_awaited_once()
                context.close.assert_awaited_once()
                await lens.aclose()

    async def test_upload_rejects_invalid_mime_and_untrusted_redirects(self):
        lens = GoogleLensReverseEngine()
        response = SimpleNamespace(status=303, headers={}, dispose=AsyncMock())
        context = SimpleNamespace(request=SimpleNamespace(post=AsyncMock(return_value=response)))
        url, error = await lens._upload_for_vsrid_url(context, b"bad")
        self.assertFalse(url)
        self.assertTrue(error)
        context.request.post.assert_not_awaited()
        for loc in ("https://other.org/search", "https://example.org@www.google.com/", "http://127.0.0.1"):
            response.headers["location"] = loc
            url, error = await lens._upload_for_vsrid_url(context, _PNG)
            self.assertFalse(url)
            self.assertTrue(error)
        response.headers["location"] = "/search?vsrid=sample"
        url, error = await lens._upload_for_vsrid_url(context, _PNG)
        self.assertTrue(url.startswith("https://lens.google.com/search?"))
        self.assertFalse(error)

    async def test_filter_blocks_media_and_leaves_result_scripts_and_requests(self):
        for kind in ("image", "font", "media", "script", "xhr", "document"):
            route = SimpleNamespace(
                request=SimpleNamespace(resource_type=kind, url="https://www.google.com/search"),
                abort=AsyncMock(),
                continue_=AsyncMock(),
            )
            await _filter_resources(route)
            expected = route.abort if kind in {"image", "font", "media"} else route.continue_
            expected.assert_awaited_once()

    async def test_shutdown_waits_for_active_search_but_skips_new_uploads(self):
        lens = GoogleLensReverseEngine()
        ctx = SimpleNamespace(close=AsyncMock())
        lens._context = ctx
        entered, release = asyncio.Event(), asyncio.Event()

        async def upload(context, image_bytes):
            entered.set()
            await release.wait()
            return "", "test"

        with patch.object(lens, "_upload_for_vsrid_url", side_effect=upload) as call:
            pending = asyncio.create_task(lens.search(image_bytes=_PNG))
            await asyncio.wait_for(entered.wait(), 1)
            close = asyncio.create_task(lens.aclose())
            await asyncio.sleep(0)
            self.assertTrue((await lens.search(image_bytes=_PNG)).error)
            ctx.close.assert_not_awaited()
            release.set()
            await asyncio.gather(pending, close)
        call.assert_awaited_once()
        ctx.close.assert_awaited_once()
