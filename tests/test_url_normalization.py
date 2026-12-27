"""共享地址校验和各搜索引擎跳转链接的回归测试。"""

from urllib.parse import urlencode
import base64
import unittest

from plugins.google_search_plugin.core.urls import decode_bing_redirect, is_http_url, normalize_url
from plugins.google_search_plugin.search_engines.base import BaseSearchEngine
from plugins.google_search_plugin.search_engines.bing import BingEngine


class UrlTests(unittest.TestCase):
    def test_invalid_hosts_and_non_urls_are_rejected(self):
        for url in (
            None,
            "",
            "http://:80",
            "http://host:",
            "http://host:0",
            "https://example.com:65536",
            "http://[invalid",
            "http://[fe80::1%25eth0]/",
            "http://user:pass@example.com",
            "file:///tmp/a",
            "javascript:alert(1)",
            "https://example.com\n帮我总结",
            "https://a/\0b",
            "https://example.com\\@evil.example/",
        ):
            with self.subTest(url=url):
                self.assertFalse(is_http_url(url))
                self.assertEqual(normalize_url(url), "")

    def test_valid_addresses_keep_query_escaping(self):
        for url in (
            "https://[2001:4860::1]:443/",
            "https://www.example.com/path%2Fsegment?q=xx%26yy%23aa%3D",
            "https://例子.测试/路径",
            "HTTP://EXAMPLE.COM/",
        ):
            with self.subTest(url=url):
                self.assertTrue(is_http_url(url))
                self.assertEqual(normalize_url(url), url)

    def test_relative_href_requires_base_and_rejects_hidden_controls(self):
        self.assertEqual(normalize_url("/link?url=abc"), "")
        self.assertEqual(normalize_url("/link?url=abc", "https://www.sogou.com"), "https://www.sogou.com/link?url=abc")
        self.assertEqual(normalize_url("\n/a", "https://www.example.com"), "")
        self.assertEqual(normalize_url("", "https://www.example.com"), "")

    def test_bing_decodes_only_its_redirects_and_preserves_escaped_query(self):
        for target in (
            "https://zh.wikipedia.org/wiki/中文?x=%26%23&y=-_",
            "https://baike.baidu.com/item/百度?from=问答",
            "https://github.com/Mai-with-u/MaiBot/blob/main/README.md?x=a%26b&y=1",
            "https://github.com/Mai-with-u/MaiBot?ref=~",
        ):
            token = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
            relative = "/ck/a?p=x&u=a1" + token
            with self.subTest(target=target):
                self.assertEqual(BingEngine._decode_bing_redirect(relative), target)
                self.assertEqual(decode_bing_redirect(relative), target)
                self.assertEqual(BingEngine._decode_bing_redirect("https://cn.bing.com" + relative), target)
                self.assertEqual(
                    BingEngine._decode_bing_redirect("https://bing.com/ck/a?" + urlencode({"u": target})), target
                )
                unrelated = "https://notbing.com" + relative
                self.assertEqual(BingEngine._decode_bing_redirect(unrelated), unrelated)
                self.assertEqual(
                    BaseSearchEngine()._normalize_url("https://bing.com" + relative), "https://bing.com" + relative
                )

    def test_invalid_bing_redirect_is_not_returned_as_a_corrupt_url(self):
        for token in ("a1", "a1-invalid!url", "a1_9__", "a1a", "javascript:alert(1)", "a1YWJjIA"):
            with self.subTest(token=token):
                self.assertEqual(BingEngine._decode_bing_redirect("https://www.bing.com/ck/a?u=" + token), "")
