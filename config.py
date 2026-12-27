"""google_search_plugin 配置模型。

按 PluginConfigBase 拆分为多个 section。注意 ``[models]`` section 不能叫
``model_config``——Pydantic v2 把这个名字保留给 BaseModel 的元数据属性。
"""

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from typing import Literal, cast

from pydantic import PrivateAttr, field_validator, model_validator

from maibot_sdk import Field, PluginConfigBase

from .config_migration import (
    ENGINE_LABELS,
    LEGACY_ENGINE_ORDER,
    EngineId,
    legacy_engine_order,
    migrate_backend,
)

# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

PLUGIN_VERSION = json.loads(Path(__file__).with_name("_manifest.json").read_text(encoding="utf-8"))["version"]

__all__ = [
    "ENGINE_LABELS", "LEGACY_ENGINE_ORDER", "PLUGIN_VERSION", "ActionsSection", "EngineId",
    "EngineOrderEntry", "EnginesSection", "GoogleSearchPluginConfig", "ModelsSection", "PluginSection",
    "ReverseImageSection", "SearchBackendSection", "TranslationSection", "legacy_engine_order",
]

_ENGINE_IDS = {label: engine for engine, label in ENGINE_LABELS.items()}


class PluginSection(PluginConfigBase):
    """插件基础信息"""

    __ui_icon__ = "package"

    name: str = Field(default="google_search", description="插件名称")
    version: str = Field(default=PLUGIN_VERSION, description="插件版本")
    config_version: str = Field(default="4.8.0", description="配置版本(Runner 用于兼容性校验)")
    enabled: bool = Field(default=True, description="是否启用插件")

    @field_validator("version")
    @classmethod
    def use_installed_version(cls, _value: str) -> str:
        # 宿主升级时保留已有字段，版本号应反映安装的插件，而非旧配置。
        return PLUGIN_VERSION


class ModelsSection(PluginConfigBase):
    """搜索/总结使用的 LLM 任务参数。

    section 名为 ``models`` 而非 ``model_config``——后者被 Pydantic v2 保留为
    BaseModel 的元数据属性,不能用作字段名。
    """

    __ui_icon__ = "brain"

    model_name: Literal[
        "replyer",
        "utils",
        "planner",
        "vlm",
    ] = Field(
        default="replyer",
        description=(
            "指定用于搜索和总结的系统模型 task。可选值与 host model_configs.py "
            "里的 chat 类 task 对齐(replyer/utils/planner/vlm),默认 'replyer'。"
        ),
    )
    temperature: float = Field(default=0.7, ge=0, le=2, description="模型生成温度")
    llm_timeout_seconds: int = Field(
        default=60,
        ge=1,
        le=300,
        description="单次 LLM 调用超时(秒);避免模型卡住时整个搜索 Tool 阻塞",
    )


class ActionsSection(PluginConfigBase):
    """动作组件开关"""

    __ui_icon__ = "zap"

    image_search_enabled: bool = Field(
        default=False,
        description="按需通过 You Images、Bing、搜狗和 DuckDuckGo 搜索图片，找不到时尝试下一个可用引擎。",
    )


class EngineOrderEntry(PluginConfigBase):
    engine: str = Field(default="", description="搜索引擎")

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_string(cls, value: object) -> object:
        return {"engine": value} if isinstance(value, str) else value

    @field_validator("engine")
    @classmethod
    def normalize_engine_name(cls, value: str) -> str:
        if not value or value in _ENGINE_IDS:
            return value
        if value in ENGINE_LABELS:
            return ENGINE_LABELS[cast(EngineId, value)]
        raise ValueError(f"不支持的搜索引擎：{value}")


class SearchBackendSection(PluginConfigBase):
    """搜索后端通用参数"""

    __ui_icon__ = "globe"

    default_engine: EngineId = Field(default="bing", description="仅用于迁移旧版配置的默认搜索引擎")
    engine_order: list[EngineOrderEntry] = Field(
        default_factory=lambda: [EngineOrderEntry(engine=ENGINE_LABELS[engine]) for engine in legacy_engine_order()],
        description="网页搜索引擎的尝试顺序",
        json_schema_extra={"min_items": 0, "max_items": len(ENGINE_LABELS)},
    )
    max_results: int = Field(default=15, ge=1, le=100, description="默认返回结果数量")
    timeout: int = Field(default=20, ge=1, le=120, description="搜索超时时间(秒)")
    parallel_fallback: bool = Field(
        default=False,
        description="免费网页或图片搜索等待 2 秒仍未完成时，可同时请求下一家免费引擎。开启会向多家服务发送同一个搜索词。",
    )
    proxy: str = Field(
        default="",
        description="HTTP/HTTPS 代理地址，例如 http://127.0.0.1:7890。留空表示插件不指定代理。",
    )
    strict_proxy_pinning: bool = Field(
        default=True,
        description="使用代理时先在本机解析并检查公网地址。仅在可信代理使用模拟 IP 且能阻止内网访问时关闭，由代理解析域名。",
    )
    prefer_tavily_answer: bool = Field(
        default=False,
        description="Tavily 已返回答案和来源时，直接使用该答案，省去本地模型总结。没有答案时仍由本地模型总结。",
    )
    fetch_content: bool = Field(default=True, description="是否抓取网页内容")
    content_timeout: int = Field(default=10, ge=1, le=60, description="内容抓取超时(秒)")
    max_content_length: int = Field(
        default=3000, ge=0, le=50_000, description="单条正文长度。0 表示保留直返片段，抓取网页最多提取五万字。"
    )
    max_total_direct_chars: int = Field(
        default=24_000, ge=0, le=2_000_000,
        description="直接返回给麦麦的搜索片段总长度，含标题和链接。优先保留排名靠前的完整结果。填 0 不限制总长度。",
    )
    zhihu_cookies: str = Field(
        default="",
        description="知乎专用抓取使用的 Cookie 字符串;留空则不启用知乎专用抓取。",
    )
    user_agents: list[str] = Field(
        max_length=32,
        default_factory=lambda: [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
        ],
        description="抓取网页时使用的 User-Agent 列表,会从中随机选择。",
    )

    @field_validator("proxy")
    @classmethod
    def validate_proxy(cls, value: str) -> str:
        value = value.strip()
        if not value:
            return ""
        try:
            parts = urlsplit(value)
            if (
                parts.scheme in {"http", "https"}
                and parts.hostname
                and parts.port != 0
                and parts.path in {"", "/"}
                and not parts.query
                and not parts.fragment
                and not any(c.isspace() for c in value)
            ):
                return value
        except ValueError:
            pass
        raise ValueError("请输入有效的 HTTP 或 HTTPS 代理地址")

    @field_validator("user_agents")
    @classmethod
    def clean_user_agents(cls, values: list[str]) -> list[str]:
        if any("\r" in item or "\n" in item or len(item) > 1024 for item in values):
            raise ValueError("浏览器标识必须是单行文本且不超过 1024 个字符")
        return list(dict.fromkeys(item.strip() for item in values if item.strip()))

    @model_validator(mode="before")
    @classmethod
    def fill_missing_engine_order(cls, value: object) -> object:
        return migrate_backend(value) if isinstance(value, Mapping) else value

    @field_validator("engine_order")
    @classmethod
    def deduplicate_engine_order(cls, value: list[EngineOrderEntry]) -> list[EngineOrderEntry]:
        rows: dict[str, EngineOrderEntry] = {}
        for index, row in enumerate(value, start=1):
            if not row.engine:
                raise ValueError(f"搜索引擎顺序第 {index} 行：请选择引擎或删除空行。")
            rows.setdefault(row.engine, row)
        return list(rows.values())

    @property
    def engine_ids(self) -> list[EngineId]:
        return [_ENGINE_IDS[row.engine] for row in self.engine_order]


class EnginesSection(PluginConfigBase):
    """各搜索引擎的开关与专属参数"""

    __ui_icon__ = "settings"

    # Google
    google_enabled: bool = Field(default=False, description="是否启用 Google 搜索")
    google_language: str = Field(default="zh-cn", description="搜索语言")

    # Bing
    bing_enabled: bool = Field(default=True, description="是否启用 Bing 搜索")
    bing_region: str = Field(default="zh-CN", description="Bing 搜索区域代码")

    # 搜狗
    sogou_enabled: bool = Field(default=True, description="是否启用搜狗搜索")

    # DuckDuckGo (DDGS)
    duckduckgo_enabled: bool = Field(default=True, description="是否启用 DDGS 元搜索引擎")
    duckduckgo_region: str = Field(default="wt-wt", description="搜索区域代码,例如 'us-en' 或 'cn-zh'")
    duckduckgo_backend: str = Field(
        default="auto",
        description="使用的后端。'auto' 表示自动选择,也可以指定多个,如 'duckduckgo,google,brave'",
    )
    duckduckgo_safesearch: Literal["on", "moderate", "off"] = Field(
        default="moderate",
        description="安全搜索级别",
    )
    duckduckgo_timelimit: Literal["none", "d", "w", "m", "y"] = Field(
        default="none",
        description="时间限制 (d, w, m, y;none 表示不限)",
    )

    # Tavily
    tavily_enabled: bool = Field(default=False, description="是否启用 Tavily 搜索")
    tavily_api_keys: list[str] = Field(
        max_length=50,
        default_factory=list,
        description="Tavily API key 列表，每项一把密钥；单个密钥也填写到列表中，多个密钥随机尝试",
    )
    tavily_search_depth: Literal["basic", "advanced"] = Field(default="basic", description="搜索深度")
    tavily_include_raw_content: bool = Field(default=False, description="是否返回网页原始内容")
    tavily_include_answer: bool = Field(default=True, description="是否返回 Tavily 生成的答案")
    tavily_topic: str = Field(
        default="",
        description=(
            "Tavily topic 参数(general/news);留空表示不传 topic,Tavily 走 general 模式。"
            "中文电竞/娱乐/社交场景不建议指定 news ——Tavily 的 news 索引偏向英文国际"
            "体育/政治资讯,中文检索准确率会显著下降。"
        ),
    )
    tavily_turbo: bool = Field(default=False, description="是否启用 Tavily Turbo 模式")

    # Webz.io News Search
    webz_enabled: bool = Field(default=False, description="是否启用 Webz.io News Search")
    webz_api_keys: list[str] = Field(
        max_length=50,
        default_factory=list,
        description="Webz API token 列表，每项一把；留空时使用 WEBZ_API_TOKEN，多个密钥随机尝试",
    )
    webz_days: int = Field(
        default=30,
        ge=0,
        le=30,
        description="只返回最近多少天内发布的新闻，0 表示当天，最大 30",
    )
    webz_language: str = Field(
        default="", description="文章语言，例如 english；留空时，Webz.io 可能根据搜索内容自动选择语言"
    )
    webz_country: str = Field(default="", description="来源国家的两字母代码，例如 US 或 CN；留空不限")
    webz_sentiment: Literal["auto", "positive", "negative", "neutral"] = Field(
        default="auto",
        description="情感过滤：auto 不限，或 positive、negative、neutral",
    )
    webz_domains: list[str] = Field(
        max_length=1200,
        default_factory=list,
        description="只搜索这些来源域名，每项一条；留空不限",
    )
    webz_tickers: list[str] = Field(
        max_length=1200,
        default_factory=list,
        description="相关公司的股票代码，每项一条，例如 NVDA；留空不限",
    )

    # AnySearch
    anysearch_enabled: bool = Field(default=True, description="是否启用 AnySearch 搜索")
    anysearch_api_keys: list[str] = Field(
        max_length=50,
        default_factory=list,
        description="AnySearch API key 列表，每项一把密钥；多个密钥随机尝试，留空使用匿名请求",
    )
    anysearch_tag: str = Field(default="", description="搜索能力标签，例如 code.doc；留空由 AnySearch 自动选择")
    anysearch_zone: Literal["auto", "cn", "intl"] = Field(
        default="auto", description="搜索区域：auto 自动、cn 国内、intl 国际"
    )
    anysearch_language: str = Field(default="", description="搜索语言，例如 zh-CN 或 en-US；留空使用服务端默认值")
    anysearch_params: str = Field(
        default="",
        description='标签专属参数，填写 JSON 对象，例如 {"library":"golang"}；留空不传',
    )
    anysearch_format: Literal["json", "markdown"] = Field(default="json", description="API 返回内容格式")

    # Exa
    exa_enabled: bool = Field(default=False, description="是否启用 Exa 搜索")
    exa_api_keys: list[str] = Field(
        max_length=50,
        default_factory=list,
        description="Exa API key 列表，每项一把密钥；单个密钥也填写到列表中，多个密钥随机尝试",
    )
    exa_search_type: Literal["auto", "lite", "deep-lite", "deep"] = Field(
        default="auto",
        description="搜索类型：auto 自动、lite 低延迟缓存检索、deep-lite 轻量深度检索、deep 深度检索",
    )
    exa_category: str = Field(default="", description="内容类别，例如 news、research paper、company、people；留空不限")
    exa_include_domains: list[str] = Field(
        default_factory=list, max_length=1200, description="仅搜索这些域名或路径前缀，支持子域通配符；留空不限"
    )
    exa_exclude_domains: list[str] = Field(
        default_factory=list, max_length=1200, description="排除这些域名或路径前缀，最多 1200 项；people 类别不支持"
    )
    exa_start_published_date: str = Field(
        default="", description="最早发布日期，ISO 8601 格式；company/people 类别不支持"
    )
    exa_end_published_date: str = Field(default="", description="最晚发布日期，ISO 8601 格式；留空不限")
    exa_user_location: str = Field(default="", description="搜索位置的两字母国家代码，例如 CN 或 US；留空不指定")
    exa_moderation: bool = Field(default=False, description="是否过滤不适宜内容")
    exa_objective: str = Field(default="", max_length=4096, description="补充搜索目标，最多 4096 字符；留空不传")
    exa_additional_queries: list[str] = Field(
        default_factory=list, max_length=10, description="附加查询，最多 10 项；仅 deep-lite/deep 支持"
    )
    exa_include_highlights: bool = Field(default=True, description="返回与搜索相关的原文片段，不生成总结")
    exa_highlights_query: str = Field(default="", description="原文片段的提取目标；留空使用搜索问题")
    exa_highlights_max_characters: int = Field(
        default=0, ge=0, le=1000000, description="每条结果的片段字符上限，0 使用服务端默认值"
    )
    exa_include_text: bool = Field(default=False, description="在搜索响应中返回正文，不额外调用 Contents 接口")
    exa_text_max_characters: int = Field(
        default=0, ge=0, le=1000000, description="每条结果的正文字符上限，0 使用服务端默认值"
    )
    exa_max_age_hours: int = Field(
        default=-2, ge=-2, le=720, description="服务端缓存时效：-2 自动、-1 仅缓存、0 最新、正数为小时；lite 仅支持 -2"
    )
    exa_livecrawl_timeout_ms: int = Field(
        default=0, ge=0, le=90000, description="Exa 服务端获取内容的超时毫秒数；0 使用默认值，lite 仅支持 0"
    )

    # Keenable
    keenable_enabled: bool = Field(default=False, description="是否启用 Keenable 搜索")
    keenable_api_keys: list[str] = Field(
        max_length=50,
        default_factory=list,
        description="Keenable API key 列表，每项一把密钥；多个密钥随机尝试，留空使用匿名接口（按 IP 限流）",
    )
    keenable_published_after: str = Field(
        default="", description="只返回此时间之后发布的网页，例如 7d、1mo 或 2026-01-01；留空不限"
    )

    @field_validator("anysearch_zone", mode="before")
    @classmethod
    def normalize_anysearch_zone(cls, value: object) -> object:
        # Legacy empty values mean automatic selection, not a blank select item.
        return "auto" if value == "" else value

    @field_validator("anysearch_params")
    @classmethod
    def clean_anysearch_params(cls, value: str) -> str:
        return value.strip()

    _parsed_params: tuple[str, dict] | None = PrivateAttr(default=None)

    @property
    def anysearch_params_dict(self) -> dict:
        """按原文校验缓存，兼容赋值更新以及 Pydantic 复制后替换字段。"""
        raw = self.anysearch_params
        if not raw:
            return {}
        cached = self._parsed_params
        if cached is not None and cached[0] == raw:
            return cached[1]
        try:
            params = json.loads(raw)
        except (ValueError, RecursionError):
            raise ValueError("AnySearch 标签参数必须是合法 JSON 对象") from None
        if not isinstance(params, dict):
            raise ValueError("AnySearch 标签参数必须是 JSON 对象")  # noqa: TRY004 - 向 Pydantic 报告配置值错误。
        self._parsed_params = (raw, params)
        return params

    @model_validator(mode="after")
    def validate_anysearch_params(self) -> "EnginesSection":
        if self.anysearch_params:
            try:
                _ = self.anysearch_params_dict
            except ValueError:
                # Pydantic 的赋值校验先替换字段再执行模型校验；失败时保留上一次合法值。
                previous = self._parsed_params
                object.__setattr__(self, "anysearch_params", previous[0] if previous else "")
                raise
        else:
            self._parsed_params = None
        return self

    @field_validator(
        "exa_include_domains",
        "exa_exclude_domains",
        "exa_additional_queries",
        "webz_domains",
        "tavily_api_keys",
        "webz_api_keys",
        "anysearch_api_keys",
        "exa_api_keys",
        "keenable_api_keys",
        "you_api_keys",
        "deepseek_api_keys",
    )
    @classmethod
    def clean_search_lists(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))

    @field_validator("webz_tickers")
    @classmethod
    def clean_webz_tickers(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip().upper() for value in values if value.strip()))

    @field_validator("webz_language")
    @classmethod
    def clean_webz_language(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("webz_country", "exa_user_location")
    @classmethod
    def clean_country_code(cls, value: str) -> str:
        value = value.strip().upper()
        if value and (len(value) != 2 or not value.isascii() or not value.isalpha()):
            raise ValueError("国家或地区必须是两位英文字母")
        return value

    @field_validator("exa_category")
    @classmethod
    def clean_exa_category(cls, value: str) -> str:
        return value.strip()

    @field_validator("exa_start_published_date", "exa_end_published_date")
    @classmethod
    def validate_exa_date(cls, value: str) -> str:
        value = value.strip()
        if value:
            try:
                datetime.fromisoformat(value)
            except ValueError:
                raise ValueError("Exa 发布日期必须是 ISO 8601 日期或时间") from None
        return value

    @model_validator(mode="after")
    def validate_exa_options(self) -> "EnginesSection":
        if self.exa_additional_queries and self.exa_search_type not in {"deep-lite", "deep"}:
            raise ValueError("Exa 附加查询仅支持 deep-lite/deep 模式")
        if self.exa_search_type == "lite" and (self.exa_max_age_hours != -2 or self.exa_livecrawl_timeout_ms != 0):
            raise ValueError("Exa lite 模式不支持自定义缓存时效或服务端抓取超时")
        category = self.exa_category.lower()
        if category in {"company", "people"} and (self.exa_start_published_date or self.exa_end_published_date):
            raise ValueError("Exa company/people 类别不支持发布日期过滤")
        if category == "people" and self.exa_exclude_domains:
            raise ValueError("Exa people 类别不支持排除域名")
        return self

    # You
    you_enabled: bool = Field(default=False, description="是否启用 You Search")
    you_news_enabled: bool = Field(default=False, description="是否启用 You Live News(early access)")
    you_api_keys: list[str] = Field(
        max_length=50,
        default_factory=list,
        description="You API key 列表，每项一把密钥；Search、Live News、Contents 和 Images 共用",
    )
    you_freshness: str = Field(
        default="",
        description="You 搜索时间范围(可选:day/week/month/year;留空表示不限)",
    )
    you_offset: int = Field(default=0, ge=0, le=9, description="You 搜索分页偏移量（0 至 9）")
    you_country: str = Field(default="", description="You 搜索国家代码(如 CN/US)")
    you_language: str = Field(default="", description="You 搜索语言(BCP 47,如 EN/zh-Hans)")
    you_safesearch: str = Field(
        default="",
        description="You 安全搜索级别(off/moderate/strict;留空表示使用默认值)",
    )
    you_livecrawl: str = Field(
        default="",
        description="You Livecrawl 范围(web/news/all);留空表示不启用",
    )
    you_livecrawl_formats: str = Field(
        default="",
        description="You Livecrawl 内容格式(html/markdown);留空表示不启用",
    )
    you_contents_enabled: bool = Field(default=False, description="是否启用 You Contents 抓取")
    you_contents_format: Literal["html", "markdown"] = Field(
        default="markdown",
        description="You Contents 返回内容格式",
    )
    you_contents_force: bool = Field(
        default=False,
        description="是否强制使用 You Contents(不受搜索引擎来源限制)",
    )
    you_images_enabled: bool = Field(default=False, description="是否启用 You Images(early access)")

    # DeepSeek
    deepseek_enabled: bool = Field(default=False, description="是否启用 DeepSeek 官方联网搜索")
    deepseek_api_keys: list[str] = Field(
        max_length=50,
        default_factory=list,
        description="DeepSeek API key 列表，每项一把密钥；单个密钥也填写到列表中，多个密钥随机尝试",
    )
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        description="DeepSeek 的 HTTPS 服务地址，请勿在地址内填写账号、密钥或查询参数。",
    )
    deepseek_model: str = Field(
        default="deepseek-chat",
        description="DeepSeek 调用的模型名称（默认 deepseek-chat）",
    )
    deepseek_max_tokens: int = Field(
        default=2048,
        ge=64,
        le=16_384,
        description="DeepSeek 生成答案的最大 Token 数",
    )


class ReverseImageSection(PluginConfigBase):
    """反向以图搜图（识图）参数"""

    __ui_icon__ = "scan-search"

    enabled: bool = Field(
        default=True,
        description="是否启用以图搜图工具（支持识别聊天中的图片并检索关联网页交由 Planner 总结）",
    )
    google_lens_enabled: bool = Field(
        default=True,
        description="是否优先启用 Google Lens（需本机浏览器或 Playwright，遇风控自动降级）",
    )
    google_lens_cookies: str = Field(
        default="",
        description="Google Lens 可选 Cookie 字符串（适合 Docker/无头服务器部署）；留空则使用本地持久化浏览器目录",
    )
    google_lens_profile_dir: str = Field(
        default="",
        description="留空时沿用已有浏览器资料。新建的登录资料保存在宿主分配的插件数据目录。",
    )
    google_lens_headless: bool = Field(
        default=True,
        description="Google Lens 浏览器是否使用无头模式运行",
    )
    google_lens_browser_channel: Literal["auto", "chrome", "msedge", "chromium"] = Field(
        default="auto",
        description="Google Lens 浏览器内核选择：auto 优先探测系统 Chrome/Edge 并回退内置 Chromium",
    )
    google_lens_overview_wait_seconds: int = Field(
        default=6,
        ge=0,
        le=30,
        description="已有网页结果时，最多再等多少秒读取 Google AI 概览；0 表示不额外等待。",
    )
    yandex_enabled: bool = Field(
        default=True,
        description="是否启用 Yandex 纯 HTTP 以图搜图（免 Cookie、免浏览器）",
    )
    bing_enabled: bool = Field(
        default=True,
        description="使用必应识图查找相似图片和来源，无需本机浏览器或登录。",
    )
    parallel_fallback: bool = Field(
        default=False,
        description="允许多家识图服务同时处理同一张图片。公开链接可同时交给 Yandex 和必应，Lens 等待过久时可提前请求 Yandex。",
    )
    max_results: int = Field(
        default=8,
        ge=1,
        le=20,
        description="单次以图搜图返回的最大关联页面数量",
    )
    fetch_content: bool = Field(
        default=False,
        description="是否对前 2 个关联页面额外抓取网页正文片段；默认关闭，直接把标题与链接交由 Planner 判断",
    )
    cache_ttl_seconds: int = Field(
        default=3600,
        ge=0,
        le=86400,
        description="相同图片的缓存有效时长（秒），0 表示禁用缓存",
    )


class TranslationSection(PluginConfigBase):
    """缩写翻译(神奇海螺 nbnhhsh)参数"""

    __ui_icon__ = "languages"

    enabled: bool = Field(default=True, description="是否启用缩写翻译工具")
    timeout_seconds: int = Field(default=10, ge=1, le=60, description="API 请求超时(秒)")
    max_retries: int = Field(default=3, ge=1, le=5, description="查询最多尝试次数，包含首次请求")


# ---------------------------------------------------------------------------
# Top-level plugin config
# ---------------------------------------------------------------------------


class GoogleSearchPluginConfig(PluginConfigBase):
    """google_search_plugin 顶层配置"""

    plugin: PluginSection = Field(default_factory=PluginSection)
    models: ModelsSection = Field(default_factory=ModelsSection)
    actions: ActionsSection = Field(default_factory=ActionsSection)
    search_backend: SearchBackendSection = Field(default_factory=SearchBackendSection)
    engines: EnginesSection = Field(default_factory=EnginesSection)
    reverse_image: ReverseImageSection = Field(default_factory=ReverseImageSection)
    translation: TranslationSection = Field(default_factory=TranslationSection)
