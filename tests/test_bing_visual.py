"""必应识图必须来自当前上传的面板。普通图片首页不构成识图结果。"""

import asyncio
import base64
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from plugins.google_search_plugin.search_engines.reverse_image.bing_visual import (
    BingVisualEngine,
    _upload_form,
    _image_id,
    _matches,
    _upload_result,
)
from plugins.google_search_plugin.pipelines.reverse_image_pipeline import format_reverse_image_output
from plugins.google_search_plugin.search_engines.reverse_image import ReverseImageOutput
from plugins.google_search_plugin.search_engines.reverse_image.http_base import ChallengeError, ProviderError

_IMAGE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)
_SEARCH = "https://www.bing.com/search?bcid=current&q=red+star"
_UPLOAD = "https://www.bing.com/images/search?iss=sbiupload"


def response(url=_SEARCH, origin=_UPLOAD):
    post = SimpleNamespace(method="POST", url=origin, redirected_from=None)
    intermediate = SimpleNamespace(method="GET", url=_UPLOAD + "&insightsToken=one", redirected_from=post)
    request = SimpleNamespace(method="GET", url=url, resource_type="document", redirected_from=intermediate)
    return SimpleNamespace(request=request, status=200, url=url)


class BingVisualTests(unittest.IsolatedAsyncioTestCase):
    def test_only_accepts_official_image_upload_form(self):
        self.assertTrue(_upload_form(_UPLOAD))
        for url in (
            "http://www.bing.com/images/search?iss=sbiupload",
            "https://www.bing.com:88/images/search?iss=sbiupload",
            "https://www.bing.com.example/images/search?iss=sbiupload",
            "https://www.bing.com/images/search?iss=other",
            "http://127.0.0.1",
            "https://user:pass@www.bing.com/images/search?iss=sbiupload",
        ):
            self.assertFalse(_upload_form(url))

    def test_tag_only_output_does_not_claim_to_have_found_a_website(self):
        text = format_reverse_image_output(ReverseImageOutput(engine="bing", tags=["Red star"]))
        self.assertIn("必应推测的检索词", text)
        self.assertIn("只能作为线索", text)
        self.assertNotIn("关联网页", text)

    def test_upload_must_reach_specific_result_on_bing(self):
        self.assertEqual(_image_id(_SEARCH), "current")
        self.assertTrue(_upload_result(response()))
        for url in (
            "https://www.bing.com/images?FORM=gallery",
            "https://www.bing.com/search?q=normal",
            "https://www.bing.com/search?bcid=",
            "https://www.bing.com.other.org/search?bcid=current",
            "http://www.bing.com/search?bcid=current",
        ):
            with self.subTest(url=url):
                self.assertFalse(_upload_result(response(url)))
        self.assertFalse(_upload_result(response(origin="https://untrusted.example/images/search")))
        unrelated = response()
        unrelated.request.redirected_from = None
        self.assertFalse(_upload_result(unrelated))

    def test_unwrap_and_deduplicate_sources_never_include_gallery_or_tracking_links(self):
        url = "https://www.example.org/post?from=drawing%26art&utm_source=bing"
        encoded = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
        rows = [
            {"href": "https://www.bing.com/images/search?q=red", "title": "image gallery"},
            {"href": "https://www.bing.com/ck/a?u=a1!!", "title": "broken"},
            {"href": "https://www.bing.com/ck/a?u=a1" + encoded, "title": "Red star\nillustration"},
            {"href": url, "title": "duplicate"},
            {"href": "https://example.net/two", "title": "another"},
        ]
        matches = _matches(rows, 1)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].title, "Red star illustration")
        self.assertEqual(matches[0].source, "example.org")
        self.assertEqual(matches[0].url, "https://www.example.org/post?from=drawing%26art")

    async def test_scoped_cards_and_challenge(self):
        cards = [{"href": "https://example.org/one", "title": "Red star"}]
        locator = SimpleNamespace(evaluate_all=AsyncMock(return_value=cards))
        page = SimpleNamespace(
            url=_SEARCH, evaluate=AsyncMock(return_value="Visual Matches"), locator=Mock(return_value=locator)
        )
        engine = BingVisualEngine()
        result = await engine._read_matches(page, "current", 3)
        self.assertIn("#mmwebvsi .iacfmit", page.locator.call_args.args[0])
        self.assertEqual(result.tags, ["red star"])
        self.assertEqual(result.matches[0].title, "Red star")
        page.evaluate.return_value = "One last step. Verify you are human"
        with self.assertRaises(ChallengeError):
            await engine._read_matches(page, "current", 3)
        locator.evaluate_all.assert_awaited_once()

    async def test_late_navigation_cannot_change_the_query_during_read(self):
        page = SimpleNamespace(url=_SEARCH, evaluate=AsyncMock(return_value="Visual Matches"))

        async def replace(*_):
            page.url = _SEARCH.replace("current", "unrelated")
            return [{"href": "https://example.org/one", "title": "unrelated"}]

        page.locator = Mock(return_value=SimpleNamespace(evaluate_all=replace))
        with self.assertRaises(ProviderError):
            await BingVisualEngine()._read_matches(page, "current", 3)

    async def test_captcha_stops_further_uploads_and_session_is_closed(self):
        engine = BingVisualEngine()
        session = SimpleNamespace(close=AsyncMock())
        engine._launch = AsyncMock(return_value=session)
        engine._browse = AsyncMock(side_effect=ChallengeError("verification"))
        for _ in range(2):
            self.assertTrue((await engine.search(image_bytes=_IMAGE)).captcha_triggered)
        engine._launch.assert_awaited_once()
        session.close.assert_awaited_once()

    async def test_bad_input_error_and_cancellation_do_not_leak_or_disclose_browser_state(self):
        engine = BingVisualEngine()
        session = SimpleNamespace(close=AsyncMock())
        engine._launch = AsyncMock(return_value=session)
        engine._browse = AsyncMock(side_effect=OSError("user:secret@proxy"))
        self.assertFalse((await engine.search(image_bytes=b"html")).has_useful_data)
        engine._launch.assert_not_called()
        with self.assertLogs(level="WARNING") as logs:
            result = await engine.search(image_bytes=_IMAGE)
        self.assertNotIn("secret", str(logs.output) + result.error)
        session.close.assert_awaited_once()
        engine._browse.side_effect = asyncio.CancelledError
        with self.assertRaises(asyncio.CancelledError):
            await engine.search(image_bytes=_IMAGE)
        self.assertEqual(session.close.await_count, 2)
        await engine.aclose()
        self.assertTrue((await engine.search(image_bytes=_IMAGE)).error)
        self.assertEqual(engine._launch.await_count, 2)
