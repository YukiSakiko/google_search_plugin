import unittest

from plugins.google_search_plugin.search_engines.base import BaseSearchEngine, load_api_keys, mask_api_key, tidy_text


class EngineBaseTests(unittest.TestCase):
    def test_normalizes_title_whitespace_and_unicode(self):
        self.assertEqual(tidy_text("  e\u0301\t\t搜索\u200b结果\u2060标题 \n 中文\u3000  "), "é 搜索 结果 标题 中文")
        self.assertEqual(tidy_text(None), "")
        self.assertEqual(BaseSearchEngine().tidy_text(" One    Two "), "One Two")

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
