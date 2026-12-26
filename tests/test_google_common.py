import unittest

from plugins.google_search_plugin.core.google_common import normalize_google_language


class GoogleLanguageTests(unittest.TestCase):
    def test_normalization_and_safe_header_fallback(self):
        cases = {
            "zh-cn": "zh-CN",
            "  zh_hant_tw  ": "zh-Hant-TW",
            "EN": "en",
            "es-419": "es-419",
            "": "zh-CN",
            "invalid language": "zh-CN",
            "ja\r\nX-Test: invalid": "zh-CN",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_google_language(raw), expected)
