import logging
import random
import unicodedata
from dataclasses import dataclass
from typing import Any

import aiohttp
from bs4 import BeautifulSoup

from ..core.urls import is_http_url, normalize_url

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/92.0.4515.131 Safari/537.36",
    "Accept": "*/*",
    "Connection": "keep-alive",
    "Accept-Language": "en-GB,en;q=0.5",
}

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/92.0.4515.131 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:89.0) Gecko/20100101 Firefox/89.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/92.0.4515.131 Safari/537.36",
]


def load_api_keys(config: dict[str, Any]) -> list[str]:
    """仅读取配置中的密钥，去除空项、首尾空白和重复值。"""
    values = config.get("api_keys")
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        return []
    return list(dict.fromkeys(key.strip() for key in values if isinstance(key, str) and key.strip()))


class ApiKeyMixin:
    api_keys: list[str]

    def _init_api_keys(self, config: dict[str, Any]) -> None:
        self.api_keys = load_api_keys(config)

    def has_api_keys(self) -> bool:
        return bool(self.api_keys)

    def _pick_api_key(self) -> str | None:
        if not self.api_keys:
            return None
        return random.choice(self.api_keys)

    def _iter_api_keys(self) -> list[str]:
        if not self.api_keys:
            return []
        return random.sample(self.api_keys, k=len(self.api_keys))


def mask_api_key(api_key: str | None) -> str:
    return "<configured>" if api_key else "<empty>"


def tidy_text(text: str) -> str:
    """规范化标题和摘要中的空白，保留直接返回给 Planner 的原始正文。"""
    if not isinstance(text, str) or not text:
        return ""
    text = unicodedata.normalize("NFC", text).replace("\u200b", " ").replace("\u2060", " ")
    return " ".join(text.split())


@dataclass(slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    abstract: str = ""
    rank: int = 0
    content: str = ""
    published_at: str = ""


class BaseSearchEngine:
    """搜索引擎基类"""

    config: dict[str, Any]
    TIMEOUT: int
    max_results: int
    headers: dict[str, str]
    proxy: str | None

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        timeout = self.config.get("timeout", 10)
        self.TIMEOUT = timeout if timeout > 0 else 10
        self.max_results = max(self.config.get("max_results", 10), 1)
        self.headers = HEADERS.copy()
        self.proxy = self.config.get("proxy")

    def _set_selector(self, selector: str) -> str:
        """获取页面元素选择器

        Args:
            selector: 选择器名称

        Returns:
            CSS选择器字符串
        """
        raise NotImplementedError()

    async def _get_next_page(self, query: str) -> str:
        """获取搜索页面HTML

        Args:
            query: 搜索查询

        Returns:
            HTML内容
        """
        raise NotImplementedError()

    async def _get_html(self, url: str, data: dict[str, Any] | None = None) -> str:
        """获取HTML内容

        Args:
            url: 目标URL
            data: POST数据（可选）

        Returns:
            HTML字符串
        """
        headers = self.headers.copy()
        headers["Referer"] = url
        headers["User-Agent"] = random.choice(USER_AGENTS)
        async with aiohttp.ClientSession() as session:
            if data:
                async with session.post(
                    url, headers=headers, data=data, timeout=aiohttp.ClientTimeout(total=self.TIMEOUT), proxy=self.proxy
                ) as resp:
                    resp.raise_for_status()
                    return await resp.text()
            else:
                async with session.get(
                    url, headers=headers, timeout=aiohttp.ClientTimeout(total=self.TIMEOUT), proxy=self.proxy
                ) as resp:
                    resp.raise_for_status()
                    return await resp.text()

    tidy_text = staticmethod(tidy_text)
    _is_valid_url = staticmethod(is_http_url)

    _normalize_url = staticmethod(normalize_url)

    async def search(self, query: str, num_results: int) -> list[SearchResult]:
        """执行搜索

        Args:
            query: 搜索查询
            num_results: 期望的结果数量

        Returns:
            搜索结果列表
        """
        try:
            resp = await self._get_next_page(query)
            soup = BeautifulSoup(resp, "html.parser")

            links_selector = self._set_selector("links")
            if not links_selector:
                return []
            links = soup.select(links_selector)
            logger.info(f"Found {len(links)} link elements using selector '{links_selector}'")

            results = []
            title_selector = self._set_selector("title")
            url_selector = self._set_selector("url")
            text_selector = self._set_selector("text")

            for idx, link in enumerate(links):
                # 处理标题 - 不进行URL解码，只进行文本清理
                title_elem = link.select_one(title_selector)
                title = self.tidy_text(title_elem.text) if title_elem else ""

                # 处理URL - 使用新的规范化方法
                url_elem = link.select_one(url_selector)
                url_raw = url_elem.get("href") if url_elem else ""
                url = self._normalize_url(url_raw)

                # 处理摘要 - 不进行URL解码，只进行文本清理
                snippet = ""
                if text_selector:
                    snippet_elem = link.select_one(text_selector)
                    snippet = self.tidy_text(snippet_elem.text) if snippet_elem else ""

                # 只有当标题和URL都有效时才添加结果
                if title and url:
                    results.append(SearchResult(title=title, url=url, snippet=snippet, abstract=snippet, rank=idx))

            logger.info(f"Returning {len(results[:num_results])} search results for query '{query}'")
            return results[:num_results]
        except (aiohttp.ClientError, OSError, ValueError) as exc:
            logger.warning("搜索页面解析失败，异常类型 %s", type(exc).__name__)
            return []
