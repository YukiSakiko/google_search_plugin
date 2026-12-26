import unittest

from pydantic import ValidationError

from plugins.google_search_plugin.config import EnginesSection, ModelsSection, SearchBackendSection, TranslationSection


class ConfigBoundsTests(unittest.TestCase):
    def test_numeric_bounds_preserve_small_content_limits_and_webz_result_count(self):
        for model, field, low, high in (
            (ModelsSection, "temperature", 0, 2),
            (ModelsSection, "llm_timeout_seconds", 1, 300),
            (SearchBackendSection, "max_results", 1, 100),
            (SearchBackendSection, "timeout", 1, 120),
            (SearchBackendSection, "content_timeout", 1, 60),
            (SearchBackendSection, "max_content_length", 0, 50_000),
            (EnginesSection, "you_offset", 0, 9),
            (EnginesSection, "deepseek_max_tokens", 64, 16_384),
            (TranslationSection, "timeout_seconds", 1, 60),
            (TranslationSection, "max_retries", 1, 5),
        ):
            for value in (low, high):
                with self.subTest(field=field, value=value):
                    self.assertEqual(getattr(model(**{field: value}), field), value)
            for value in (low - 1, high + 1):
                with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                    model(**{field: value})

    def test_proxy_and_browser_headers(self):
        proxy = "https://user:test@proxy.example:7890"
        self.assertEqual(SearchBackendSection(proxy=f" {proxy} ").proxy, proxy)
        self.assertEqual(SearchBackendSection(proxy="  ").proxy, "")
        for bad in ("socks5://host", "host", "https://", "http://host:65536", "http://host/path", "http://my host"):
            with self.subTest(proxy=bad), self.assertRaises(ValidationError):
                SearchBackendSection(proxy=bad)
        self.assertEqual(SearchBackendSection(user_agents=["", " UA ", "UA"]).user_agents, ["UA"])
        for bad_list in (["x\r\nHeader: value"], ["a"] * 33):
            with self.assertRaises(ValidationError):
                SearchBackendSection(user_agents=bad_list)

    def test_api_keys_are_cleaned_independently_and_lists_have_hard_limits(self):
        for field in EnginesSection.model_fields:
            if field.endswith("_api_keys"):
                with self.subTest(field=field):
                    values = ["token-1", " token-1 ", " ", "token-2"]
                    self.assertEqual(getattr(EnginesSection(**{field: values}), field), ["token-1", "token-2"])
                    with self.assertRaises(ValidationError):
                        EnginesSection(**{field: ["token"] * 51})
        for field in ("webz_domains", "webz_tickers"):
            with self.assertRaises(ValidationError):
                EnginesSection(**{field: ["item"] * 1201})
        self.assertEqual(EnginesSection(exa_category=" people ").exa_category, "people")
