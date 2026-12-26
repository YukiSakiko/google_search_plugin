"""共享地址校验和各搜索引擎跳转链接的回归测试。"""

import unittest

from plugins.google_search_plugin.core.urls import is_http_url, normalize_url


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
