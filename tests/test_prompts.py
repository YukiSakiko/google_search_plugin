import time
import unittest

from plugins.google_search_plugin.pipelines.prompts import (
    MAX_PROMPT_CHARS,
    build_summarize_prompt,
    build_url_summarize_prompt,
    format_results_for_prompt,
)
from plugins.google_search_plugin.search_engines.base import SearchResult


class PromptTests(unittest.TestCase):
    def test_injected_time_and_explicit_page_length_share_the_total_budget(self):
        now = time.gmtime(0)
        text = "正" * 16_000
        for limit, expected in ((5, 5), (9000, 9000)):
            page = build_url_summarize_prompt(
                bot_name="Bot", url="https://example.com", content=text, max_content_length=limit, now=now
            )
            self.assertIn("1970-01-01 00:00:00", page)
            self.assertEqual(page.count("正"), expected)
            self.assertIn("\n[任务]\n", page)
        prompt = build_summarize_prompt(bot_name="Bot", question="Q", formatted_results=text, now=now)
        self.assertIn("1970-01-01 00:00:00", prompt)
        self.assertEqual(len(prompt), MAX_PROMPT_CHARS)

    def test_prefer_existing_body_and_keep_line_breaks(self):
        items = [
            SearchResult("One", "https://example.com", "snippet", "abstract", content="first\nsecond"),
            SearchResult("Two", "", "snippet", "use abstract"),
            SearchResult("Three", "", "use snippet"),
        ]
        sources = format_results_for_prompt(items)
        self.assertIn("first\nsecond", sources)
        self.assertIn("use abstract", sources)
        self.assertIn("use snippet", sources)
        self.assertNotIn("\nabstract", sources)
        self.assertEqual(
            format_results_for_prompt(items[:1], max_content_length=5), "1. One https://example.com\nfirst"
        )
        prompt = build_summarize_prompt(bot_name="Bot", question="multi\nline", formatted_results=sources)
        self.assertIn("\n[搜索问题]\nmulti\nline", prompt)
        self.assertNotIn("\n        [", prompt)

    def test_huge_sources_share_space_and_cannot_displace_task(self):
        items = [SearchResult(f"title-{i}", "https://example.com", "", content="a" * 100_000) for i in range(100)]
        sources = format_results_for_prompt(items)
        self.assertLessEqual(len(sources), 10_000)
        self.assertIn("title-99", sources)
        prompt = build_summarize_prompt(bot_name="B" * 5000, question="q" * 20000, formatted_results=sources)
        self.assertLessEqual(len(prompt), MAX_PROMPT_CHARS)
        self.assertTrue(prompt.endswith("[你的回答]"))
        page = build_url_summarize_prompt(bot_name="Bot", url="u" * 20000, content="a" * 100_000)
        self.assertLessEqual(len(page), MAX_PROMPT_CHARS)
        self.assertTrue(page.endswith("[你的总结]"))
