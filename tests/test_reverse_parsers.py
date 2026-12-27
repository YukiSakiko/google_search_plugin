import json
import unittest

from plugins.google_search_plugin.search_engines.reverse_image.base import (
    ReverseImageMatch,
    deduplicate_matches,
    normalize_match_url,
)
from plugins.google_search_plugin.search_engines.reverse_image.yandex_visual import YandexVisualEngine


def state(**kwargs):
    payload = json.dumps({"initialState": kwargs})
    return f"<div data-state='{payload}'></div>"


class ReverseParserTests(unittest.TestCase):
    def test_yandex_ignores_embedded_state_text_in_scripts_and_comments_after_long_navigation(self):
        prefix = "<nav>Navigation</nav>" * 500
        fake = state(cbirSites={"sites": [{"url": "https://example.org/invalid"}]})
        real = state(cbirSites={"sites": [{"url": "https://example.org/real"}]})
        for ignored in (f"<script>const fake = `{fake}`</script>", f"<!-- {fake} -->"):
            result, _ = YandexVisualEngine.parse_sites_html(prefix + ignored + real)
            self.assertEqual([item.url for item in result], ["https://example.org/real"])

    def test_invalid_addresses_are_closed_and_signed_queries_preserved(self):
        for url in ("https://[::1/bad", "https://example.org:0", "http://user:pw@host/", "https://host/a\nb"):
            self.assertEqual(normalize_match_url(url), "")
        signed = "https://example.org/a?x=A%2fb%20C&key&v=1&v=2"
        self.assertEqual(normalize_match_url(signed + "&utm_source=news"), signed)
        self.assertEqual(normalize_match_url(signed), signed)
        first = deduplicate_matches([ReverseImageMatch(" ", signed, " ")], 1)[0]
        self.assertEqual(first.title, "example.org")

    def test_yandex_prioritizes_sites_over_earlier_similar_results_and_bounds_tags(self):
        doc = state(
            cbirSimilar={"thumbs": [{"linkUrl": "/?img_url=https://example.org/related"}]},
            cbirTags={"tags": [{"text": f"tag{i}"} for i in range(7)]},
        ) + state(
            cbirSites={"sites": [{"url": "https://example.org/real"}]},
            cbirTags={"tags": [{"text": f"tag{i}"} for i in range(6, 12)]},
        )
        matches, tags = YandexVisualEngine.parse_sites_html(doc, 1)
        self.assertEqual([item.url for item in matches], ["https://example.org/real"])
        self.assertEqual(tags, [f"tag{i}" for i in range(8)])

    def test_yandex_similar_data_also_filters_spam_and_malformed_urls(self):
        doc = state(cbirSimilar={"thumbs": [
            {"linkUrl": "https://[bad"},
            {"linkUrl": "/?img_url=https://example.org/spam", "title": "剧 场 版 作 品"},
            {"linkUrl": "/?img_url=https://example.org/good", "title": "good"},
        ]})
        matches, _ = YandexVisualEngine.parse_sites_html(doc, 1)
        self.assertEqual([item.title for item in matches], ["good"])
        self.assertTrue(YandexVisualEngine._is_captcha_response("", "Подтвердите, что вы не робот"))

    def test_yandex_similar_duplicates_do_not_consume_the_result_limit(self):
        thumbs = [
            {"linkUrl": "/?img_url=https://example.org/a"},
            {"linkUrl": "/?img_url=https://example.org/a%3Futm_medium%3Dsocial"},
            {"linkUrl": "/?img_url=https://example.org/b"},
        ]
        matches, _ = YandexVisualEngine.parse_sites_html(state(cbirSimilar={"thumbs": thumbs}), 2)
        self.assertEqual([match.url for match in matches], ["https://example.org/a", "https://example.org/b"])
