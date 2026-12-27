from unittest.mock import patch
import codecs
import unittest

from plugins.google_search_plugin.core import html


class HtmlDecodingTests(unittest.TestCase):
    def test_malformed_charset_and_latin1_default_do_not_corrupt_utf8(self):
        expected = "<p>中文正文</p>"
        for name in (None, "utf8mb4", "none", "ISO-8859-1", "latin1", "unicode_escape", "zlib", "invalid\0charset"):
            with self.subTest(name=name):
                self.assertEqual(html.decode_html(expected.encode(), name), expected)
        self.assertEqual(html.decode_html(codecs.BOM_UTF8 + expected.encode(), "GBK"), expected)

    def test_truncated_utf8_that_also_decodes_as_gb18030(self):
        raw = "中文正文".encode() + b"\xe6\x96"
        self.assertNotIn("中文正文", raw.decode("gb18030"))
        self.assertEqual(html.decode_html(raw, "utf-8"), "中文正文\ufffd")
        self.assertEqual(html.decode_html(raw, None), "中文正文\ufffd")

    def test_declared_and_implicit_gb18030(self):
        for meta in (
            '<meta charset="gbk">',
            "<META CHARSET=gb2312>",
            '<meta content="text/html; charset=GB18030">',
            "",
        ):
            source = meta + "<p>中文正文</p>"
            with self.subTest(meta=meta):
                self.assertEqual(html.decode_html(source.encode("gb18030"), None), source)


class ArticleTests(unittest.TestCase):
    def test_script_heavy_spa_uses_one_small_tree_and_never_imports_article_extractor(self):
        raw = (
            "<html><head><meta charset='utf-8'><title>站点</title></head>"
            "<body><div id='app'><main>请启用 JavaScript 继续阅读。</main></div>"
            '<script type="application/json">{"payload":"' + "x" * 150_000 + '"}</script>'
            "<footer>页脚</footer></body></html>"
        ).encode()
        with (
            patch.object(html.lxml_html, "fromstring", wraps=html.lxml_html.fromstring) as parse,
            patch.object(html, "_article_extractor", side_effect=AssertionError("短页面无需正文提取器")),
        ):
            self.assertEqual(html.extract_article(raw, "utf-8", "", 3000), "请启用 JavaScript 继续阅读。")
        parse.assert_called_once()
        self.assertLess(len(parse.call_args.args[0]), 500)
        self.assertIn('<script type="application/json"></script>', parse.call_args.args[0])

    def test_inline_script_filter_keeps_ambiguous_markup_and_plain_text(self):
        script = b"<script>" + b"a" * 4096 + b"</script>"
        for source in (
            b"<textarea>" + script + b"</textarea>",
            b"<div title='" + script + b"'>visible</div>",
            b"<!--" + script + b"-->",
            b"<script data-value='>'>" + b"a" * 4096 + b"</script>",
            b"<script>" + b"a" * 4096 + b"<section></script>",
            script[:-9],
        ):
            self.assertIs(html._compact_markup(source), source)
        self.assertEqual(html.extract_article(script, "utf-8", "", 0, "text/plain"), script.decode("ascii"))
        with patch.object(html, "_article_extractor") as extract:
            extract.return_value.return_value = "表格说明" * 40
            source = b"<article><table><tr><td>42</td></tr></table></article>"
            self.assertEqual(html.extract_article(b"<body>" + script + source + b"</body>", None, "", 4), "表格说明")
            extract.assert_called_once()

    def test_navigation_preserves_interleaved_text_and_unknown_structures(self):
        nav = b"<aside><span>Navigation</span></aside>"
        different = b"<aside><span>Different label</span></aside>"
        source = b"<body>" + nav * 377 + different + b"<div>first</div>" + nav + b"<div>last</div></body>"
        self.assertEqual(html._compact_markup(source), source.replace(nav * 377 + different, b""))
        result = html.extract_article(source, "utf-8", "", 3000)
        self.assertIn("first", result)
        self.assertIn("last", result)
        self.assertNotIn("Navigation", result)
        self.assertNotIn("Different label", result)
        distinct = b"".join(b"<aside><span>%d</span></aside>" % i for i in range(500))
        source = b"<body>" + distinct + b"<main>visible</main></body>"
        self.assertEqual(html.extract_article(source, "utf-8", "", 3000), "visible")
        self.assertLess(len(html._compact_markup(source)), 128)
        for source in (b"<textarea>" + nav * 300 + b"</textarea>", (different + b"<section>keep</section>") * 300):
            self.assertIs(html._compact_markup(source), source)

    def test_compaction_matches_full_tree_for_articles_tables_and_mixed_layouts(self):
        nav = "".join(f"<aside><a href='/n/{i}'>导航 {i}</a></aside>" for i in range(180))
        state = '<script type="application/json">{"data":"' + "x" * 20_000 + '"}</script>'
        paragraph = "<p>正文单元中包含普通文本、数字 42 和 <strong>强调标签</strong>。</p>"
        for layout in (
            "<article><header><h1>主标题</h1></header>" + paragraph * 6 + "</article>",
            "<article>" + paragraph * 5 + "<table><tr><td>表格内容</td><td>42</td></tr></table></article>",
            "<main><h2>标题</h2>" + paragraph * 4 + "<ul><li>条目一</li><li>条目二</li></ul></main>",
            "<section><article>" + paragraph * 3 + "</article><article>" + paragraph * 4 + "</article></section>",
        ):
            raw = f"<html><body>{nav}{state}{layout}<footer>页脚</footer></body></html>".encode()
            self.assertLess(len(html._compact_markup(raw)), len(raw) // 4)
            for limit in (0, 50, 3000):
                with self.subTest(limit=limit, layout=layout[:30]):
                    with patch.object(html, "_compact_markup", side_effect=lambda data: data):
                        expected = html.extract_article(raw, "utf-8", "https://example.org/news", limit)
                    actual = html.extract_article(raw, "utf-8", "https://example.org/news", limit)
                    self.assertEqual(actual, expected)
                    self.assertIn("正文单元", actual)
                    self.assertNotIn("导航", actual)
                    self.assertNotIn("页脚", actual)

    def test_simple_semantic_article_uses_only_declared_paragraphs(self):
        source = (
            "<body><nav>navigation</nav><main><article><h1>标题</h1>"
            "<p>前<strong>强调</strong>后</p><p>Python <em>event</em> loop</p>"
            f"<p>{'段落内容' * 200}</p></article></main></body>"
        ).encode()
        with patch.object(html, "_article_extractor", side_effect=AssertionError("unnecessary article extraction")):
            expected = "标题\n前强调后\nPython event loop\n" + "段落内容" * 200
            for limit in (0, 1, 200, len(expected)):
                with self.subTest(limit=limit):
                    self.assertEqual(
                        html.extract_article(source, None, "", limit), expected[:limit] if limit else expected
                    )

    def test_article_header_is_not_site_navigation_and_breaks_do_not_merge_words(self):
        source = (
            "<body><header>站点导航</header><article><header><h1>文章标题</h1></header>"
            "<p>first<br>second</p><p>尾段</p></article></body>"
        ).encode()
        self.assertEqual(html.extract_article(source, None, "", 3000), "文章标题\nfirst\nsecond\n尾段")

    def test_complex_or_nonexclusive_article_still_uses_extractor(self):
        plain = "<article><p>第一段</p><p>第二段</p></article>"
        for source in (
            plain + plain,
            plain + "<p>其他正文</p>",
            "<article><table><tr><td>表格</td></tr></table></article>",
            "<article><p>" + "开头" * 30 + "</p><p>第二段</p><table><tr><td>表格</td></tr></table></article>",
            "<article><p>第一段<br>第二行</p><p>第二段</p></article>",
            "<article><p>第一段</p>不应遗漏<p>第二段</p></article>",
            "<main>不应遗漏" + plain + "</main>",
            "<section>" + plain + "不应遗漏</section>",
            "<article><p>只有一个段落</p><p>   </p></article>",
        ):
            raw = ("<body><script>" + "x" * 200 + "</script>" + source + "</body>").encode()
            with self.subTest(source=source), patch.object(html, "_article_extractor") as extract:
                extract.return_value.return_value = "提取到的正文" * 50
                self.assertEqual(html.extract_article(raw, None, "", 20), ("提取到的正文" * 50)[:20])
                extract.assert_called_once()

    def test_script_only_empty_and_plaintext(self):
        for source in (b"", b"  ", b"<script>alert('private')</script>", b'<?xml version="1.0"?>'):
            self.assertIsNone(html.extract_article(source, None, "", 3000))
        self.assertEqual(html.extract_article(b"a < b && c > d", None, "", 300, "text/plain"), "a < b && c > d")

    def test_single_tree_and_no_navigation_or_scripts(self):
        for content in ("短正文", "说明内容很清楚。" * 100):
            source = (
                "<html><head><title>site</title><script>bad()</script></head><body><nav>navigation</nav>"
                f"<article><p>{content}</p></article><footer>footer</footer></body></html>"
            ).encode()
            with patch.object(html.lxml_html, "fromstring", wraps=html.lxml_html.fromstring) as parse:
                result = html.extract_article(source, None, "https://example.org/", 200)
                self.assertEqual(result, content[:200])
                self.assertEqual(parse.call_count, 1)

    def test_fragment_preserves_text_after_script_and_zero_limit(self):
        self.assertEqual(html.extract_fragment("<p>前<script>private</script>后</p>", 0), "前后")
        self.assertEqual(html.extract_fragment("<p>完整的文字</p>", 2), "完整")
        self.assertEqual(html.extract_article("正文".encode(), None, "", -1), "正文")
        self.assertIsNone(html.parse_html("<br>" * 120001))

    def test_fragment_stops_before_tail_and_preserves_split_entities(self):
        class FirstBlockOnly(str):
            def __getitem__(self, index):
                if isinstance(index, slice) and index.stop > 4096:
                    raise AssertionError("正文已足够，不应再读尾部")
                return super().__getitem__(index)

        long_paragraph = FirstBlockOnly("<p>" + "正文" * 100_000 + "</p>")
        self.assertEqual(html.extract_fragment(long_paragraph, 3000), "正文" * 1500)
        body = "字" * 4092 + "&amp;继续"
        source = "<p>" + body + "<script>private</script>结束</p><nav><b>导航</b></nav><p>尾段</p>"
        self.assertEqual(html.extract_fragment(source, 5000), "字" * 4092 + "&继续结束\n尾段")
        source = "<p> 前 " + " " * 6000 + "</p><p> 后 </p>"
        self.assertEqual(html.extract_fragment(source, 3), "前\n后")
