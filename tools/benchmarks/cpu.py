"""Tier A · 同输入解析、提示词构造、配置及满载缓存写入。"""

from itertools import count
import json

from plugins.google_search_plugin.pipelines import zhihu_extractor
from plugins.google_search_plugin.pipelines.content_fetcher import ContentFetcher
from plugins.google_search_plugin.pipelines.prompts import build_summarize_prompt
from plugins.google_search_plugin.plugin import GoogleSearchPlugin
from plugins.google_search_plugin.search_engines.bing import BingEngine
from plugins.google_search_plugin.search_engines.exa import ExaEngine
from plugins.google_search_plugin.search_engines.google import GoogleEngine
from plugins.google_search_plugin.search_engines.reverse_image.bing_visual import BingVisualEngine
from plugins.google_search_plugin.search_engines.reverse_image.yandex_visual import YandexVisualEngine
from plugins.google_search_plugin.search_engines.webz import WebzEngine

from . import measure


def _eviction(args):
    sequence = count()
    if args.legacy:
        from plugins.google_search_plugin.translators.base import TranslationResult
        from plugins.google_search_plugin.translators.nbnhhsh import NbnhhshTranslator

        store = NbnhhshTranslator({})
        values = [TranslationResult(str(i), ["ok"], "test") for i in range(1001 + args.warmup + args.samples)]

        def insert():
            store._save_to_cache(values[next(sequence)])

    else:
        from plugins.google_search_plugin.core.cache import AsyncTTLCache

        cache = AsyncTTLCache(maxsize=1000, ttl=3600)
        keys = [str(i) for i in range(1001 + args.warmup + args.samples)]

        def insert():
            cache.put(keys[next(sequence)], ("ok",))

    for _ in range(1000):
        insert()
    return insert


async def run(args):
    # 相同的无关 DOM、条数与链接，避免对比仅提取首条和遍历全页的不同工作量。
    padding = "".join(f"<aside><span>Navigation item {i:04d}</span></aside>" for i in range(1500))
    source = "https://example.org/entry/"
    bing_doc = (
        "<body>"
        + padding
        + '<ol id="b_results">'
        + "".join(
            f'<li class="b_algo"><h2><a href="{source}{i}">Python {i}</a></h2>'
            '<div class="b_caption"><p>Example snippet</p></div></li>'
            for i in range(12)
        )
        + "</ol></body>"
    )
    google_doc = (
        "<body>"
        + padding
        + "".join(
            f'<div class="Gx5Zad"><div class="sHTlR"><a href="{source}{i}"><h3>Python {i}</h3></a></div>'
            '<div class="lQigmf">Example snippet</div></div>'
            for i in range(12)
        )
        + "</body>"
    )
    sites = [{"url": source + str(i), "title": f"Title {i}"} for i in range(8)]
    yandex_state = json.dumps({"initialState": {"cbirSites": {"sites": sites}}})
    yandex_doc = padding + f"""<div data-state='{yandex_state}'></div>"""
    visual_doc = (
        padding
        + '<div id="mmwebvsi">'
        + "".join("<a m='" + json.dumps({"purl": item["url"], "t": item["title"]}) + "'></a>" for item in sites)
        + "</div>"
    )
    bing, google = BingEngine({}), GoogleEngine({})
    if args.legacy:
        from bs4 import BeautifulSoup

        def parse_bing():
            return bing._parse_page_results(BeautifulSoup(bing_doc, "html.parser"), ["python"])

        def parse_google():
            return google._parse(google_doc)

    else:

        def parse_bing():
            return bing._parse_page_results(bing_doc, ["python"], 12)

        def parse_google():
            return google._parse(google_doc, 12)[0]

    def parse_bing_visual():
        return BingVisualEngine.parse_sbi_html(visual_doc, 8)

    def parse_yandex():
        return YandexVisualEngine.parse_sites_html(yandex_doc, 8)[0]

    results = {}
    for name, parse, size in (
        ("bing", parse_bing, 12),
        ("google", parse_google, 12),
        ("bing_visual", parse_bing_visual, 8),
        ("yandex", parse_yandex, 8),
    ):
        if [item.url for item in parse()] != [source + str(i) for i in range(size)]:
            raise AssertionError(f"{name} 提取的链接或顺序不一致")
        results[name] = measure(parse, args)

    spa = (
        "<html><body>"
        + padding
        + "<script>"
        + "var a=1;" * 9500
        + "</script><div id='app'>Benchmark SPA body</div></body></html>"
    ).encode()

    def extract():
        return ContentFetcher._extract_page(spa, "utf-8", source, 3000)

    if "Benchmark SPA body" not in (extract() or ""):
        raise AssertionError("SPA 正文丢失")
    results["spa"] = {**measure(extract, args), "html_bytes": len(spa)}
    article = (
        "<html><body><article><h1>Bench</h1>"
        + "".join(f"<p>Paragraph {i}: " + "regular text " * 74 + "</p>" for i in range(155))
        + "</article></body></html>"
    ).encode()

    def extract_article():
        return ContentFetcher._extract_page(article, "utf-8", source, 3000)

    assert "regular text" in extract_article()
    results["article"] = {**measure(extract_article, args), "html_bytes": len(article)}
    zhihu = '<script type="text/json" id="js-initialData">{"initialState":{"x":1}}</script>'
    zhihu_doc = padding * 12 + zhihu

    def parse_zhihu():
        return zhihu_extractor.ZhihuExtractor._extract_initial_data(zhihu_doc)

    if parse_zhihu()["initialState"]["x"] != 1:
        raise AssertionError("知乎 SSR 载荷不一致")
    results["zhihu_ssr"] = {**measure(parse_zhihu, args), "html_bytes": len(zhihu_doc)}
    if not args.legacy:
        invalid = "https://www.zhihu.com/people/fixture"
        assert zhihu_extractor._parse_zhihu_target(invalid) is None
        results["zhihu_reject"] = measure(lambda: zhihu_extractor._parse_zhihu_target(invalid), args)

    text = ("A test paragraph with multiple lines.\n" * 280)[:10_000]

    def prompt():
        return build_summarize_prompt(bot_name="Bot", question="Q", formatted_results=text)

    assert text in prompt()
    results["prompt"] = {**measure(prompt, args), "unindented": "\n[任务]\n" in prompt()}
    domains = [f"a{i}.example.org" for i in range(1200)]
    other = [f"b{i}.example.org" for i in range(1200)]
    exa = ExaEngine({"include_domains": domains, "exclude_domains": other})
    assert exa._build_payload("test", 5)["includeDomains"] == domains
    results["exa_2400"] = measure(lambda: exa._build_payload("test", 5), args)
    webz = WebzEngine({"domains": domains})
    assert webz._string_list("domains") == domains
    results["webz_1200"] = measure(lambda: webz._string_list("domains"), args)
    results["translation_evict"] = measure(_eviction(args), args)
    results["ui_schema"] = measure(lambda: GoogleSearchPlugin.build_config_schema(plugin_id="search"), args)
    return results
