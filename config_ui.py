"""WebUI 展示布局；虚拟分块的 name 始终指向原有 TOML 配置节。"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .config import ENGINE_LABELS

_HIDDEN_FIELDS = frozenset({("search_backend", "default_engine")})


@dataclass(frozen=True)
class _Section:
    source: str
    title: str
    description: str
    fields: dict[str, str | tuple[str, str]]


_TABS = {
    "basic": (
        "常用设置",
        {
            "search": _Section(
                "search_backend",
                "搜索设置",
                "每行选一个搜索引擎，排在最上面的优先使用。",
                {
                    "engine_order": (
                        "搜索引擎顺序",
                        "从上到下依次尝试，拖动每行左侧的手柄可调整顺序。请求失败或没有结果时尝试下一个，找到结果就停止。只用列表中已启用且满足密钥要求的引擎；移除后不再尝试，清空后不进行网页搜索。",
                    ),
                    "max_results": (
                        "搜索结果数量",
                        "每次网页搜索期望返回的条数。Keenable 最多返回 50 条，Webz.io 最多返回 100 条，实际结果可能更少。这两个引擎优先保留完整片段，受直返结果总长度限制。",
                    ),
                    "fetch_content": (
                        "额外抓取网页正文",
                        "搜索后额外抓取网页正文。关闭可减少请求和延迟，不影响引擎自带的内容或答案。",
                    ),
                    "proxy": (
                        "代理地址",
                        "可填写 HTTP 或 HTTPS 代理。留空时插件不指定代理，DDGS 可能使用自己的代理设置。网页和图片下载都会检查目标是否为公网地址。",
                    ),
                },
            ),
            "model": _Section(
                "models",
                "总结模型",
                "复用麦麦已有的模型任务，无需在这里重复配置模型接口。",
                {
                    "model_name": (
                        "总结使用的模型任务",
                        "搜索结果总结使用的宿主模型任务，通常保持 replyer；具体模型由麦麦对应任务的配置决定。",
                    ),
                },
            ),
            "images": _Section(
                "actions",
                "图片搜索",
                "按需开启；候选图片由麦麦决定是否发送，不受网页搜索顺序影响。",
                {
                    "image_search_enabled": "启用图片搜索",
                },
            ),
            "reverse_image": _Section(
                "reverse_image",
                "以图搜图（识图）",
                "识别聊天中的图片出处、角色或梗图；默认优先 Google Lens，遇风控自动降级到 Yandex 和 Bing。",
                {
                    "enabled": (
                        "启用以图搜图",
                        "让麦麦查找图片出处、角色和梗图。识图会将图片或链接交给启用的服务，请勿上传私人图片。",
                    ),
                },
            ),
            "translation": _Section(
                "translation",
                "缩写翻译",
                "通过神奇海螺 nbnhhsh 查询网络缩写和黑话。",
                {
                    "enabled": "启用缩写翻译",
                },
            ),
            "plugin": _Section(
                "plugin",
                "插件开关",
                "控制整个插件是否启用。",
                {
                    "enabled": "启用插件",
                },
            ),
        },
    ),
    "engines": (
        "搜索引擎",
        {
            "google": _Section(
                "engines",
                "Google",
                "通用网页与跨语言资料检索；需可访问 Google 的网络环境。",
                {
                    "google_enabled": "启用 Google",
                    "google_language": "搜索语言",
                },
            ),
            "bing": _Section(
                "engines",
                "Bing",
                "通用网页与图片检索，适合日常资料查询；需可访问 Bing 的网络环境。",
                {
                    "bing_enabled": "启用 Bing",
                    "bing_region": "搜索区域",
                },
            ),
            "sogou": _Section(
                "engines",
                "搜狗",
                "偏中文网页与图片检索；需可访问搜狗的网络环境。",
                {
                    "sogou_enabled": "启用搜狗",
                },
            ),
            "duckduckgo": _Section(
                "engines",
                "DuckDuckGo / DDGS",
                "聚合多个搜索后端，适合补充检索；网络需可访问所选后端。",
                {
                    "duckduckgo_enabled": "启用 DDGS",
                },
            ),
            "tavily": _Section(
                "engines",
                "Tavily",
                "面向 AI 应用提供检索资料与答案；需可访问 Tavily API 的网络环境。",
                {
                    "tavily_enabled": "启用 Tavily",
                    "tavily_api_keys": "API 密钥列表",
                },
            ),
            "webz": _Section(
                "engines",
                "Webz.io News Search",
                "检索近 30 天的全球新闻；需可访问 Webz.io API 的网络环境。",
                {
                    "webz_enabled": "启用 Webz.io News Search",
                    "webz_api_keys": "API 密钥列表",
                },
            ),
            "anysearch": _Section(
                "engines",
                "AnySearch",
                "通用网页检索与正文片段获取；需可访问 AnySearch API 的网络环境。",
                {
                    "anysearch_enabled": (
                        "启用 AnySearch",
                        "默认启用。按搜索顺序轮到它时，会向 AnySearch 发送搜索词。未填密钥时使用匿名公共额度。",
                    ),
                    "anysearch_api_keys": "API 密钥列表",
                },
            ),
            "exa": _Section(
                "engines",
                "Exa",
                "语义检索与研究资料查找；需可访问 Exa API 的网络环境。",
                {
                    "exa_enabled": "启用 Exa",
                    "exa_api_keys": "API 密钥列表",
                },
            ),
            "keenable": _Section(
                "engines",
                "Keenable",
                "网页检索，可不填密钥使用匿名接口；需可访问 Keenable API 的网络环境。",
                {
                    "keenable_enabled": (
                        "启用 Keenable",
                        "启用并加入搜索顺序后，轮到 Keenable 时就会向它发送搜索内容。无论是否填写密钥，服务商默认都会记录搜索内容、搜索结果和 IP 地址。",
                    ),
                    "keenable_api_keys": "API 密钥列表",
                },
            ),
            "you": _Section(
                "engines",
                "You Search",
                "面向 AI 应用检索网页与新闻资料；需可访问 You API 的网络环境。",
                {
                    "you_enabled": "启用 You Search",
                    "you_api_keys": "API 密钥列表",
                },
            ),
            "deepseek": _Section(
                "engines",
                "DeepSeek 联网搜索",
                "结合联网资料生成回答；需可访问 DeepSeek API 的网络环境。",
                {
                    "deepseek_enabled": "启用 DeepSeek",
                    "deepseek_api_keys": "API 密钥列表",
                },
            ),
        },
    ),
    "advanced": (
        "高级设置",
        {
            "fetch_advanced": _Section(
                "search_backend",
                "请求与网页抓取",
                "调整超时、单页正文长度和特殊站点抓取；通常无需修改。",
                {
                    "timeout": (
                        "搜索请求超时（秒）",
                        "单个引擎的超时秒数。轮换密钥共用这段时间。普通搜索最多等待设置值的两倍，最长 45 秒。DeepSeek 联网生成单独计时。",
                    ),
                    "parallel_fallback": "同时尝试备用免费引擎",
                    "strict_proxy_pinning": "使用代理时在本机校验公网地址",
                    "content_timeout": "正文抓取超时（秒）",
                    "max_content_length": (
                        "单页正文上限（字符）",
                        "单页正文及 AnySearch/Exa 直返片段的字符上限。填 0 保留完整直返片段，网页最多提取五万字。DeepSeek 生成的答案不受此设置影响。",
                    ),
                    "max_total_direct_chars": "直返结果总长度（字符）",
                    "prefer_tavily_answer": "直接使用 Tavily 的答案",
                    "zhihu_cookies": "知乎 Cookie",
                    "user_agents": "User-Agent 列表",
                },
            ),
            "model_advanced": _Section(
                "models",
                "总结模型参数",
                "仅影响插件通过宿主模型进行的本地总结。",
                {
                    "temperature": ("生成温度", "本地搜索总结的生成温度；不影响 DeepSeek 服务端直接生成的答案。"),
                    "llm_timeout_seconds": (
                        "单次模型调用超时（秒）",
                        "单次本地 LLM 总结调用的超时秒数，并非整个搜索流程的总超时。",
                    ),
                },
            ),
            "reverse_image_advanced": _Section(
                "reverse_image",
                "以图搜图引擎参数",
                "配置 Google Lens 持久化目录或 Cookie、备用引擎与正文补充策略。",
                {
                    "google_lens_enabled": (
                        "启用 Google Lens",
                        "优先使用 Google Lens。需要本机浏览器和可访问 Google 的网络，遇到验证时会尝试其他已启用的服务。",
                    ),
                    "google_lens_cookies": (
                        "Google Lens 登录 Cookie",
                        "无桌面环境时可填写 Google 登录 Cookie。请妥善保存，已有自定义浏览器资料时优先使用该目录。",
                    ),
                    "google_lens_profile_dir": (
                        "Google Lens 持久化目录",
                        "桌面端可在此页登录 Google。留空时沿用旧目录，新登录资料保存到宿主分配的插件数据目录。",
                    ),
                    "google_lens_headless": (
                        "Google Lens 无头模式",
                        "开启后在后台无界面运行浏览器；本地排障或需要观察页面时可临时关闭。",
                    ),
                    "google_lens_browser_channel": (
                        "Google Lens 浏览器内核",
                        "仅用于 Google Lens。auto 依次尝试本机 Chrome、Edge 和 Playwright 安装的 Chromium。",
                    ),
                    "google_lens_overview_wait_seconds": (
                        "等待 Google AI 概览（秒）",
                        "如果关联网页先出现，默认最多再等 6 秒。概览一出现就返回；设为 0 则不额外等待。",
                    ),
                    "yandex_enabled": ("启用 Yandex 识图", "用 Yandex 查找相似图片和相关网页，无需登录。"),
                    "bing_enabled": (
                        "启用 Bing 视觉搜索",
                        "将图片或公网图片链接交给必应识图，无需浏览器或登录。若只有检索词，会明确标为线索。",
                    ),
                    "parallel_fallback": "允许多家服务同时识图",
                    "max_results": ("以图搜图结果数量", "每次以图搜图返回给麦麦的最大关联页面条数。"),
                    "fetch_content": (
                        "额外抓取关联网页正文",
                        "开启后会额外抓取前 2 个关联页面的正文片段；默认关闭以加快响应，麦麦可按需再用 web_search 访问具体链接。",
                    ),
                    "cache_ttl_seconds": (
                        "同图缓存时长（秒）",
                        "相同图片的缓存有效秒数，避免群聊反复发送同一张表情包时重复请求；0 表示关闭缓存。",
                    ),
                },
            ),
            "duckduckgo_advanced": _Section(
                "engines",
                "DDGS 高级参数",
                "自定义元搜索后端、区域和结果过滤。",
                {
                    "duckduckgo_region": "搜索区域",
                    "duckduckgo_backend": "元搜索后端",
                    "duckduckgo_safesearch": "安全搜索级别",
                    "duckduckgo_timelimit": "搜索时间范围",
                },
            ),
            "tavily_advanced": _Section(
                "engines",
                "Tavily 高级参数",
                "中文日常搜索通常保持默认，主题留空即可。",
                {
                    "tavily_search_depth": "搜索深度",
                    "tavily_include_answer": "返回引擎生成的答案",
                    "tavily_include_raw_content": "返回网页原始内容",
                    "tavily_topic": "搜索主题",
                    "tavily_turbo": "启用 Turbo 模式",
                },
            ),
            "anysearch_advanced": _Section(
                "engines",
                "AnySearch 搜索参数",
                "按需指定搜索类别、区域、语言和底层引擎参数。",
                {
                    "anysearch_tag": "搜索类别标签",
                    "anysearch_zone": (
                        "搜索区域",
                        "auto 自动选择搜索区域，cn 使用国内区域，intl 使用国际区域；自动模式不向 API 传入区域限制。",
                    ),
                    "anysearch_language": "搜索语言",
                    "anysearch_params": (
                        "底层引擎参数（JSON）",
                        "可选的 JSON 对象字符串，仅填写对应底层引擎支持的参数；留空不额外传参。",
                    ),
                    "anysearch_format": "返回内容格式",
                },
            ),
            "exa_advanced": _Section(
                "engines",
                "Exa 搜索参数",
                "按需筛选来源、发布时间和内容类别，或调整研究查询。",
                {
                    "exa_search_type": (
                        "搜索类型",
                        "auto 自动选择，lite 优先速度，deep-lite 和 deep 用于研究检索。附加检索词仅适用于后两种模式。",
                    ),
                    "exa_category": (
                        "内容类别",
                        "可选的内容分类；company/people 不支持发布时间过滤，people 也不支持排除域名。",
                    ),
                    "exa_include_domains": ("限定搜索域名", "仅检索这些域名或 URL 前缀，每项一条；留空不限定来源。"),
                    "exa_exclude_domains": (
                        "排除搜索域名",
                        "排除这些域名或 URL 前缀，每项一条；people 分类不支持此选项。",
                    ),
                    "exa_start_published_date": (
                        "最早发布时间",
                        "可选的 ISO 8601 时间，用于限定最早发布时间；company/people 分类不支持。",
                    ),
                    "exa_end_published_date": (
                        "最晚发布时间",
                        "可选的 ISO 8601 时间，用于限定最晚发布时间；company/people 分类不支持。",
                    ),
                    "exa_user_location": "用户位置",
                    "exa_moderation": "内容审核",
                    "exa_objective": "研究目标",
                    "exa_additional_queries": (
                        "补充检索查询",
                        "仅 deep-lite 和 deep 支持附加检索词，每行一项，最多 10 项。",
                    ),
                },
            ),
            "exa_content": _Section(
                "engines",
                "Exa 内容参数",
                "调整返回片段、正文长度和服务端内容新鲜度；lite 不支持自定义抓取参数。",
                {
                    "exa_include_highlights": "返回相关片段",
                    "exa_highlights_query": ("片段提取查询", "用于提取相关片段的查询；留空使用搜索查询。"),
                    "exa_highlights_max_characters": (
                        "片段字符上限",
                        "每条结果的相关片段字符上限；0 使用服务端默认值。",
                    ),
                    "exa_include_text": "返回网页正文",
                    "exa_text_max_characters": ("正文字符上限", "每条结果的网页正文字符上限；0 使用服务端默认值。"),
                    "exa_max_age_hours": (
                        "允许的缓存时长（小时）",
                        "-2 由服务端自动决定，-1 仅使用缓存，0 请求最新内容，1-720 为允许的缓存小时数；lite 只能使用 -2。",
                    ),
                    "exa_livecrawl_timeout_ms": (
                        "服务端实时抓取超时（毫秒）",
                        "服务端实时抓取超时，单位为毫秒；0 使用默认值，1-90000 指定超时；lite 只能使用 0。",
                    ),
                },
            ),
            "keenable_advanced": _Section(
                "engines",
                "Keenable 搜索参数",
                "按需限制网页发布时间。",
                {
                    "keenable_published_after": "最早发布时间",
                },
            ),
            "webz_advanced": _Section(
                "engines",
                "Webz.io News Search 参数",
                "按需限制发布时间、语言、国家、情感、来源域名和股票代码。",
                {
                    "webz_days": ("最近天数", "0 表示只看当天，30 表示最近 30 天；按发布日期过滤。"),
                    "webz_language": "文章语言",
                    "webz_country": ("来源国家", "来源国家的两字母代码，例如 US；留空不限。"),
                    "webz_sentiment": ("情感", "auto 不限情感，也可以选择 positive、negative 或 neutral。"),
                    "webz_domains": ("来源域名", "只保留这些来源域名，每项一条；留空不限。"),
                    "webz_tickers": ("股票代码", "相关公司的股票代码，每项一条，例如 NVDA；留空不限。"),
                },
            ),
            "you_advanced": _Section(
                "engines",
                "You 搜索参数",
                "按需限制搜索范围；Live News 需要账号开通 early access 权限。",
                {
                    "you_news_enabled": "启用 You Live News",
                    "you_freshness": "搜索时间范围",
                    "you_offset": "搜索分页偏移",
                    "you_country": "搜索国家",
                    "you_language": "搜索语言",
                    "you_safesearch": "安全搜索级别",
                    "you_livecrawl": "实时抓取范围",
                    "you_livecrawl_formats": "实时抓取格式",
                },
            ),
            "you_extensions": _Section(
                "engines",
                "You 正文与图片扩展",
                "可选的 Contents 和 Images 服务，后者需要 early access 权限。",
                {
                    "you_contents_enabled": "启用 You Contents 正文抓取",
                    "you_contents_format": "Contents 正文格式",
                    "you_contents_force": (
                        "对其他引擎结果使用 Contents",
                        "允许对其他引擎的结果使用 You Contents；仍需开启网页正文抓取和 You Contents，并提供有效密钥。",
                    ),
                    "you_images_enabled": (
                        "启用 You Images",
                        "需账号开通 early access 权限，并在常用设置开启图片搜索；与 You Search、Contents 共用搜索引擎页的 You 密钥列表。",
                    ),
                },
            ),
            "deepseek_advanced": _Section(
                "engines",
                "DeepSeek 接口参数",
                "仅在需要修改接口地址、模型或答案长度时调整。",
                {
                    "deepseek_base_url": "API 基础地址",
                    "deepseek_model": "联网搜索模型",
                    "deepseek_max_tokens": "答案最大 Token 数",
                },
            ),
            "translation_advanced": _Section(
                "translation",
                "缩写翻译请求参数",
                "仅影响神奇海螺 nbnhhsh 请求，不影响网页搜索。",
                {
                    "timeout_seconds": "请求超时（秒）",
                    "max_retries": "最多尝试次数",
                },
            ),
            "plugin_info": _Section(
                "plugin",
                "插件信息",
                "用于版本识别，保持现有值；仅在配置迁移或插件发布时调整。",
                {
                    "name": "插件名称",
                    "version": "插件版本",
                    "config_version": "配置版本",
                },
            ),
        },
    ),
}


def build_config_ui_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """重组 SDK Schema，不修改默认值、字段类型或配置读写路径。"""
    schema = deepcopy(schema)
    sections: dict[str, Any] = {}
    mapped: set[tuple[str, str]] = set()
    tabs: list[dict[str, Any]] = []
    for tab_id, (title, blocks) in _TABS.items():
        tabs.append({"id": tab_id, "title": title, "sections": list(blocks)})
        for section_id, spec in blocks.items():
            source = schema["sections"][spec.source]
            fields: dict[str, Any] = {}
            for order, (field_name, display) in enumerate(spec.fields.items()):
                field = source["fields"][field_name]
                label, hint = (display, field["description"]) if isinstance(display, str) else display
                mapped.add((spec.source, field_name))
                path = f"{spec.source}.{field_name}"
                field.update(
                    label=label,
                    hint=hint,
                    order=order,
                )
                if path == "search_backend.engine_order":
                    field["item_fields"] = {
                        "engine": {
                            **field["item_fields"]["engine"],
                            "type": "select",
                            "choices": list(ENGINE_LABELS.values()),
                            "placeholder": "请选择引擎",
                        }
                    }
                if path in {"search_backend.zhihu_cookies", "reverse_image.google_lens_cookies"}:
                    field["ui_type"] = "password"
                if spec.source == "engines" and field_name.endswith("_api_keys"):
                    field["hint"] = (
                        "每项填写一把 API 密钥，只有一把时添加一项即可；多项自动轮换。"
                        "列表会明文显示密钥，分享截图或配置前请隐藏。"
                    )
                    field["placeholder"] = "添加一把 API 密钥"
                    if field_name == "anysearch_api_keys":
                        field["hint"] = "留空可使用 AnySearch 匿名搜索，额度由服务端限制。" + field["hint"]
                    elif field_name == "keenable_api_keys":
                        field["hint"] = "留空可使用 Keenable 匿名接口，按 IP 限流。" + field["hint"]
                    elif field_name == "webz_api_keys":
                        field["hint"] = "留空时使用 WEBZ_API_TOKEN。" + field["hint"]
                    elif field_name == "you_api_keys":
                        field["hint"] = "You 搜索、新闻、正文和图片服务共用此列表。" + field["hint"]
                if section_id == "plugin_info":
                    field["disabled"] = True
                fields[field_name] = field
            # 字典键只标识展示分块，name 才是 WebUI 读取和保存的真实配置节。
            sections[section_id] = {
                **source,
                "name": spec.source,
                "title": spec.title,
                "description": spec.description,
                "collapsed": tab_id == "advanced",
                "order": len(sections),
                "fields": fields,
            }
    # 新增了配置字段却尚未设计专属布局时，保留 SDK 原始控件和真实写回路径。
    for name, source in schema["sections"].items():
        extra = {
            key: field
            for key, field in source["fields"].items()
            if (name, key) not in mapped and (name, key) not in _HIDDEN_FIELDS
        }
        if extra:
            extra_id = f"{name}_other"
            sections[extra_id] = {
                **source,
                "name": name,
                "title": "其他设置",
                "fields": extra,
                "collapsed": True,
                "order": len(sections),
            }
            tabs[-1]["sections"].append(extra_id)
    return {**schema, "sections": sections, "layout": {"type": "tabs", "tabs": tabs}}
