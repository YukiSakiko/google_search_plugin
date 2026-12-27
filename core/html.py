"""网页字符集识别和单次 DOM 正文提取，调用方在线程池中执行。"""

from __future__ import annotations

import codecs
import logging
import re
from functools import cache
from html.parser import HTMLParser
from threading import local

from lxml import etree
from lxml import html as lxml_html

logger = logging.getLogger(__name__)
_META_CHARSET = re.compile(rb"""<meta\b[^>]{0,1024}?\bcharset\s*=\s*['"]?\s*([a-z0-9._-]+)""", re.IGNORECASE)
_XML_DECLARATION = re.compile(r"^\s*<\?xml\b[^>]*\?>", re.IGNORECASE)
_ATTRIBUTES = rb"""(?:\s(?:[^<>"']++|"[^<>"]*+"|'[^<>']*+')*+)?"""
_SCRIPT_OPEN = re.compile(rb"<script" + _ATTRIBUTES + rb">")
_RAW_CONTEXT = re.compile(rb"<(?:textarea|xmp|plaintext|iframe|noembed|noscript|script)\b", re.IGNORECASE)
_NAVIGATION = re.compile(
    rb"<(?P<tag>aside|nav|footer)" + _ATTRIBUTES + rb">"
    rb"(?:[^<]++|</?(?:a|span|b|strong|em|i|li|ul|p|div)" + _ATTRIBUTES + rb">)*+"
    rb"</(?P=tag)>\s*+"
)
_NAVIGATION_RUN = re.compile(rb"(?:" + _NAVIGATION.pattern + rb")++")
_NOISE = ("script", "style", "noscript", "nav", "header", "footer", "aside", "iframe", "template", "svg")
_CONTAINERS = {"body", "div", "main", "section"}
_ARTICLE_BLOCKS = {"p", "h1", "h2", "h3", "h4", "h5", "h6"}
_TEXT_LEAVES = _CONTAINERS | _ARTICLE_BLOCKS | {"span"}
_INLINE_TAGS = {"a", "b", "em", "i", "mark", "s", "small", "span", "strong", "sub", "sup", "u"}
_CHARSETS = re.compile(
    r"(?:utf-8(?:-sig)?|utf-16(?:-be|-le)?|utf-32(?:-be|-le)?|gb18030|big5(?:hkscs)?|shift_jis|"
    r"euc_jp|euc_kr|iso2022_jp|iso8859-\d+|cp\d+|koi8-[ru]|ascii)"
)


class _Parsers(local):
    """每个工作线程复用自己的解析器，避免跨线程争用 libxml2 解析上下文。"""

    def __init__(self) -> None:
        self.html = lxml_html.HTMLParser(no_network=True, remove_comments=True)
        self.article_headers = etree.XPath("descendant-or-self::article/header")


_parsers = _Parsers()


def _charset(value: str | None) -> str | None:
    if not value:
        return None
    try:
        name = codecs.lookup(value.strip()).name
    except (LookupError, ValueError):
        return None
    if name in {"gbk", "gb2312"}:
        return "gb18030"
    # 排除历史 HTTP 默认值和非网页编码器，不能让服务端选择任意 Python codec。
    if name == "iso8859-1" or not _CHARSETS.fullmatch(name):
        return None
    return name


def decode_html(raw: bytes, http_charset: str | None) -> str:
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig", errors="replace")
    if raw.startswith((codecs.BOM_UTF32_BE, codecs.BOM_UTF32_LE)):
        return raw.decode("utf-32", errors="replace")
    if raw.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        return raw.decode("utf-16", errors="replace")
    if http_charset in {"utf-8", "utf8"}:
        try:
            return raw.decode("utf-8")
        except UnicodeError:
            pass
    meta = _META_CHARSET.search(raw[:4096])
    candidates = (_charset(http_charset), _charset(meta[1].decode("ascii")) if meta else None, "utf-8", "gb18030")
    for encoding in dict.fromkeys(candidates):
        if not encoding:
            continue
        try:
            return raw.decode(encoding)
        except UnicodeError:
            if encoding == "utf-8":
                # 少量损坏的 UTF-8 也可能完全符合 GB18030 字节序列，不能因此把整页中文改成乱码。
                partial = raw.decode("utf-8", errors="replace")
                if partial.count("\ufffd") <= 2 and not partial.replace("\ufffd", "").isascii():
                    return partial
    return raw.decode("utf-8", errors="replace")


@cache
def _article_extractor():
    # trafilatura 首次导入较慢，只在确实抓取正文的工作线程中加载一次。
    from trafilatura import extract

    return extract


def _text(tree: lxml_html.HtmlElement, max_length: int) -> str:
    parts = []
    length = 0
    for part in tree.itertext():
        text = part.strip()
        if not text:
            continue
        parts.append(text)
        length += len(text) + 1
        if max_length > 0 and length > max_length:
            break
    result = "\n".join(parts)
    return result[:max_length] if max_length > 0 else result


def parse_html(text: str) -> lxml_html.HtmlElement | None:
    if not text or text.isspace():
        return None
    # 即使未超字节上限，数十万个空标签也能让 DOM 占用远超原始文本。
    if len(text) > 120_000 and text.count("<") > 120_000:
        return None
    try:
        return lxml_html.fromstring(
            _XML_DECLARATION.sub("", text, count=1),
            parser=_parsers.html,
        )
    except (etree.ParserError, etree.XMLSyntaxError, ValueError):
        return None


class _TextComplete(Exception):
    """片段的可见文字已经达到上限。"""


class _FragmentParser(HTMLParser):
    """知乎片段只需要可见文字，按标记分行，不能在任意输入分块处断行。"""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.remaining = limit
        self.hidden: list[str] = []
        self.lines: list[str] = []
        self.current: list[str] = []
        self.width = 0

    def _finish_line(self) -> None:
        if self.current:
            line = "".join(self.current).rstrip()
            self.lines.append(line)
            self.remaining -= len(line) + 1
            self.current.clear()
            self.width = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _NOISE:
            self.hidden.append(tag)
        elif not self.hidden:
            self._finish_line()

    def handle_endtag(self, tag: str) -> None:
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
        else:
            self._finish_line()

    def handle_data(self, data: str) -> None:
        if self.hidden:
            return
        if not self.current:
            data = data.lstrip()
        if not data:
            return
        room = self.remaining - self.width
        if room > 0:
            self.current.append(data[:room])
            self.width += len(data)
        if len(data) >= room and (visible := data.rstrip()) and len(visible) >= room:
            raise _TextComplete


def extract_fragment(text: str, max_length: int) -> str:
    if not text:
        return ""
    parser = _FragmentParser(max_length if max_length > 0 else len(text) + 1)
    offset = 0
    try:
        while offset < len(text):
            # 未闭合脚本会留在解析器缓冲区，扩大分块避免反复扫描同一长段内容。
            end = offset + max(4096, len(parser.rawdata))
            parser.feed(text[offset:end])
            offset = end
        parser.close()
    except _TextComplete:
        return "\n".join([*parser.lines, "".join(parser.current)])[:max_length]
    except (AssertionError, ValueError):
        return ""
    parser._finish_line()
    return "\n".join(parser.lines)


def _simple_article(body: lxml_html.HtmlElement, limit: int) -> str | None:
    """独占页面的纯文字或标题、段落文章可直接读取。混排、表格和列表留给正文提取器。"""
    node = body
    while node.tag in _CONTAINERS and len(node) == 1:
        if (node.text or "").strip() or (node[0].tail or "").strip():
            return None
        node = node[0]
    if node.tag in _TEXT_LEAVES and not len(node):
        value = (node.text or "").strip()
        return value[:limit] if limit > 0 else value
    if node.tag != "article" or (node.text or "").strip():
        return None
    parts = []
    paragraphs = length = 0
    for child in node:
        if child.tag not in _ARTICLE_BLOCKS or (child.tail or "").strip():
            return None
        if len(child) and any(n.tag not in _INLINE_TAGS for n in child.iterdescendants()):
            return None
        # 即使文本预算耗尽，也要确认后续没有表格、列表或其他混排内容。
        if limit > 0 and length > limit and paragraphs >= 2:
            continue
        value = child.text_content() if len(child) else (child.text or "")
        line = " ".join(value.split())
        if not line:
            continue
        parts.append(line)
        paragraphs += child.tag == "p"
        length += len(line) + 1
    if paragraphs < 2:
        return None
    article = "\n".join(parts)
    return article[:limit] if limit > 0 else article


def _markup_boundary(raw: bytes, start: int, offset: int = 0) -> bool:
    # 属性、注释或文本框里出现的标签样例不能视作真实元素。
    return (
        raw.rfind(b"<", offset, start) <= raw.rfind(b">", offset, start)
        and raw.rfind(b"<!--", offset, start) <= raw.rfind(b"-->", offset, start)
        and not _RAW_CONTEXT.search(raw, offset, start)
    )


def _repeated_navigation(raw: bytes) -> tuple[int, int]:
    """预先收缩连续的简单导航区，保留第一份让 DOM 正常处理边界。"""
    if len(raw) < 8192 or not (match := _NAVIGATION.search(raw, 0, 16384)):
        return 0, 0
    start, first = match.span()
    block = width = first - start
    view = memoryview(raw)
    end = first
    # 按已匹配长度倍增比较，避免为重复区分配中间副本。
    while raw.startswith(view[start : start + width], end):
        end += width
        width *= 2
    while width > block:
        width //= 2
        if raw.startswith(view[start : start + width], end):
            end += width
    if end == first:
        # 导航文字不同也可安全移除完整的连续区块，限制单次正则扫描量。
        run = _NAVIGATION_RUN.match(raw, first, first + 128 * 1024)
        if run:
            end = run.end()
    if end - first < 4096 or not _markup_boundary(raw, start):
        return 0, 0
    return first, end


def _compact_markup(raw: bytes) -> bytes:
    """减少解码和建树前的冗余输入，大脚本只移除不含标记的负载，保留开闭标签。"""
    if len(raw) < 2048:
        return raw
    keep, offset = _repeated_navigation(raw)
    start = raw.find(b"<script", offset, offset + 16384)
    if start >= 0 and (opening := _SCRIPT_OPEN.match(raw, start, start + 1024)):
        end = raw.find(b"<", opening.end())
        if (
            end - opening.end() >= (len(raw) - offset + keep) // 2
            and raw.startswith(b"</script>", end)
            and _markup_boundary(raw, start, offset)
        ):
            return raw[:keep] + raw[offset : opening.end()] + raw[end:]
    return raw[:keep] + raw[offset:] if offset else raw


def extract_article(
    raw: bytes, http_charset: str | None, url: str, max_length: int, content_type: str = "text/html"
) -> str | None:
    if content_type == "text/plain":
        text = decode_html(raw, http_charset).strip()
        return (text[:max_length] if max_length > 0 else text) or None
    compact = _compact_markup(raw)
    was_compacted = compact is not raw
    text = decode_html(compact, http_charset)
    del compact
    tree = parse_html(text)
    if tree is None:
        return None
    # article 自身的 header 通常包含标题，清除站点页眉前先保留其子节点。
    for header in _parsers.article_headers(tree):
        header.drop_tag()
    etree.strip_elements(tree, *_NOISE, with_tail=False)
    body = tree.find("body")
    if body is None:
        body = tree
    article = _simple_article(body, max_length)
    if article is not None:
        return article or None
    if was_compacted or len(text) > 200:
        try:
            extracted = _article_extractor()(
                tree,
                url=url.partition("?")[0].partition("#")[0],
                fast=True,
                include_comments=False,
                include_tables=True,
            )
        except (ImportError, etree.LxmlError, ValueError, TypeError, RecursionError) as exc:
            logger.debug("正文提取失败，改用页面文字，异常类型 %s", type(exc).__name__)
        else:
            if extracted and len(extracted.strip()) > 80:
                cleaned = extracted.strip()
                return cleaned[:max_length] if max_length > 0 else cleaned
    return _text(body, max_length) or None
