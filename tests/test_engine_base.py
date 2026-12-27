from unittest.mock import patch
from urllib.parse import urlsplit
import unittest

from plugins.google_search_plugin.core import urls
from plugins.google_search_plugin.search_engines.base import BaseSearchEngine, load_api_keys, mask_api_key, tidy_text


class EngineBaseTests(unittest.TestCase):
    def test_url_parts_and_escaped_source_are_available_without_reparsing(self):
        direct = "HTTPS://EXAMPLE.org/a%2Fb?value=%3F%23#"
        with patch.object(urls, "urlsplit", wraps=urlsplit) as split:
            parsed = urls.parse_bing_redirect(direct)
            self.assertEqual(parsed.url, direct)
            self.assertEqual(parsed.parts.hostname, "example.org")
            self.assertEqual(parsed.parts.path, "/a%2Fb")
            split.assert_called_once_with(direct)
        self.assertEqual(urls.normalize_url(direct, "https://www.bing.com"), direct)
        self.assertIsNone(urls.parse_http_url("/a\nb", "https://example.com"))

    def test_result_limit_is_positive_and_never_exceeds_configuration(self):
        engine = BaseSearchEngine({"max_results": 3})
        self.assertEqual([engine._limit(count) for count in (-1, 0, 1, 2, 10)], [3, 3, 1, 2, 3])
        self.assertEqual(BaseSearchEngine({"max_results": 0})._limit(0), 1)
        self.assertEqual(BaseSearchEngine({"max_results": 500})._limit(500), 100)
        for invalid in (-1, 0, None, float("inf"), float("nan")):
            with self.subTest(timeout=invalid):
                self.assertEqual(BaseSearchEngine({"timeout": invalid}).TIMEOUT, 10)

    def test_normalizes_title_whitespace_and_unicode(self):
        self.assertEqual(tidy_text("  e\u0301\t\t搜索\u200b结果\u2060标题 \n 中文\u3000  "), "é 搜索 结果 标题 中文")
        self.assertEqual(tidy_text(None), "")
        with patch("unicodedata.normalize", side_effect=AssertionError("ASCII needs no Unicode normalization")):
            self.assertEqual(BaseSearchEngine().tidy_text(" One   \t Two\n "), "One Two")

    def test_deduplicates_keys_without_echoing_any_part_in_logs(self):
        self.assertEqual(load_api_keys({"api_keys": [" abc ", "", "abc", None, "XYZ"]}), ["abc", "XYZ"])
        self.assertEqual(load_api_keys({"api_keys": " abc "}), ["abc"])
        self.assertEqual(load_api_keys({"api_key": "abc"}), [])
        for secret in ("abc", "short-123", "long-test-only-secret"):
            self.assertEqual(mask_api_key(secret), "<configured>")
        self.assertEqual(mask_api_key(""), "<empty>")

    def test_invalid_response_urls_are_rejected(self):
        engine = BaseSearchEngine()
        self.assertFalse(engine._is_valid_url("http://:80"))
        self.assertFalse(engine._is_valid_url("http://example.com/a\tb"))
        self.assertTrue(engine._is_valid_url("https://example.com/?q=%26%2F"))
