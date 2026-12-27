"""四个工具的 SDK 声明与输入输出边界。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
import asyncio
import logging
import re

from maibot_sdk import Tool
from maibot_sdk.types import ToolParameterInfo, ToolParamType

from .core.urls import is_http_url
from .pipelines.engine_chain import search_time_budget
from .pipelines.public_fetch import MAX_IMAGE_BYTES

if TYPE_CHECKING:
    from .config import GoogleSearchPluginConfig
    from .core.runtime import PluginRuntime

logger = logging.getLogger(__name__)
_URL_PREFIX = re.compile(r"^(?:[a-z][a-z0-9+.-]*://|data:|file:|https?:|javascript:)", re.IGNORECASE)
_SEARCH_LIMIT = 45
_WEB_OVERHEAD = 15
_TRANSLATION_OVERHEAD = 5
_RPC_MARGIN = 2
TOOL_RPC_LIMITS = {
    "web_search": _SEARCH_LIMIT + 60 + 2 * 300 + _WEB_OVERHEAD,
    "abbreviation_translate": 60 + _TRANSLATION_OVERHEAD,
    "image_search": 30,
    "reverse_image_search": 60,
}


def _tool_budget(tool: str, cfg: GoogleSearchPluginConfig, direct_url: bool) -> int:
    backend = cfg.search_backend
    if tool == "web_search":
        search = 0 if direct_url else search_time_budget(cfg.engines, backend, cfg.models.llm_timeout_seconds)
        fetch = backend.content_timeout if direct_url or backend.fetch_content else 0
        return search + fetch + cfg.models.llm_timeout_seconds + _WEB_OVERHEAD
    if tool == "abbreviation_translate":
        return cfg.translation.timeout_seconds + _TRANSLATION_OVERHEAD
    if tool == "reverse_image_search" and cfg.reverse_image.enabled:
        from .pipelines.reverse_image_pipeline import reverse_rpc_budget

        return reverse_rpc_budget(cfg.reverse_image, backend)
    return TOOL_RPC_LIMITS[tool]


def _first_string(*values: Any) -> str:
    return next((v.strip() for v in values if isinstance(v, str) and v.strip()), "")


def _ok(name: str, content: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "success": True, "content": content, **extra}


def _error(name: str, content: str) -> dict[str, Any]:
    return {"name": name, "success": False, "content": content, "error": content}


def _failed(name: str, exc: Exception, message: str) -> dict[str, Any]:
    logger.warning("%s 调用失败 (%s)", name, type(exc).__name__)
    if isinstance(exc, TimeoutError):
        message = "操作超时，请稍后再试。"
    return _error(name, message)


class SearchTools:
    @asynccontextmanager
    async def _tool_runtime(self, tool: str, *, direct_url: bool = False) -> AsyncIterator[PluginRuntime]:
        # 旧浏览器的释放也计入本次预算。等待期间若又发生热更新，按实际拿到的配置重新计算。
        started = asyncio.get_running_loop().time()
        config = self._effective_config()

        def cutoff(cfg: GoogleSearchPluginConfig) -> float:
            return started + min(_tool_budget(tool, cfg, direct_url), TOOL_RPC_LIMITS[tool]) - _RPC_MARGIN

        async with asyncio.timeout_at(cutoff(config)) as deadline:
            async with self._use_runtime(
                browser=(
                    tool == "reverse_image_search" and config.reverse_image.enabled
                    and config.reverse_image.google_lens_enabled
                )
            ) as runtime:
                if runtime.config is not config:
                    deadline.reschedule(cutoff(runtime.config))
                yield runtime

    @Tool(
        "web_search",
        description="联网搜索和网页阅读。需要核实事实、查找最新信息或总结指定网页时使用。",
        parameters=[
            ToolParameterInfo(
                name="question",
                param_type=ToolParamType.STRING,
                description="用于搜索引擎的搜索关键词或完整问题(将被原样送入搜索引擎),也可直接传入 URL 获取网页内容",
                required=True,
            ),
            ToolParameterInfo(
                name="tavily_topic",
                param_type=ToolParamType.STRING,
                description=(
                    "可选:Tavily topic 覆写(general/news);留空表示不传 topic。"
                    "中文场景不建议指定 news,Tavily news 索引偏向英文体育/政治新闻。"
                ),
                required=False,
            ),
        ],
    )
    async def handle_web_search(
        self,
        question: str = "",
        tavily_topic: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        tool = "web_search"
        question = _first_string(question, *(kwargs.get(k) for k in ("query", "q", "search_query", "keyword")))
        if not question:
            return _error(tool, "问题为空，无法执行搜索。")
        as_url = is_http_url(question)
        if not as_url and _URL_PREFIX.match(question):
            return _error(tool, "请提供完整的公网 HTTP 或 HTTPS 链接，地址中不要包含账号或密码。")
        topic = _first_string(tavily_topic).lower()
        try:
            async with self._tool_runtime(tool, direct_url=as_url) as runtime:
                if as_url:
                    content = await runtime.url.run(question)
                else:
                    content = await runtime.search.run(
                        question, tavily_topic_override=topic if topic in {"general", "news"} else None
                    )
            return _ok(tool, content) if content else _error(tool, "未能读取该网页，请检查地址或稍后重试。")
        except Exception as exc:  # noqa: BLE001 - 工具返回值会进入聊天，第三方异常一律脱敏。
            return _failed(tool, exc, "搜索服务暂时不可用，请稍后再试。")

    @Tool(
        "abbreviation_translate",
        description=(
            "当遇到用户消息中出现难懂的网络用语、缩写、黑话、热词或流行语时，"
            "主动查询并翻译这些词汇以帮助理解。适用于各种类型的网络语言，"
            "包括字母缩写（如yyds、u1s1）、网络黑话、当下热词、流行语等。"
            "应该识别消息中可能让人困惑的网络用语并自动查询其含义。"
        ),
        parameters=[
            ToolParameterInfo(
                name="term",
                param_type=ToolParamType.STRING,
                description="从用户消息中识别出的网络用语、缩写或热词（如：yyds、躺平、内卷等）",
                required=True,
            ),
            ToolParameterInfo(
                name="max_results",
                param_type=ToolParamType.INTEGER,
                description="返回翻译结果数量,默认 3",
                required=False,
            ),
        ],
    )
    async def handle_abbreviation_translate(
        self,
        term: str = "",
        max_results: int = 3,
        stream_id: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        tool = "abbreviation_translate"
        term = _first_string(term)
        if not term or len(term) > 64:
            return _error(tool, "请提供 1 至 64 个字符的缩写。")
        if type(max_results) is not int or max_results < 1:
            return _error(tool, "翻译结果数量必须为正整数。")
        try:
            async with self._tool_runtime(tool) as runtime:
                if not runtime.config.translation.enabled:
                    return _error(tool, "翻译功能已禁用")
                result = await runtime.translator.translate(term)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            return _failed(tool, exc, "缩写翻译服务暂时不可用，请稍后再试。")

        translations = result.translations[: min(max_results, 20)]
        if not translations:
            return _ok(tool, f"未找到「{term}」的翻译结果")
        if len(translations) == 1:
            return _ok(tool, f"网络用语「{term}」的含义是{translations[0]}。")
        lines = "\n".join(f"• {text}" for text in translations)
        return _ok(tool, f"网络用语「{term}」可能有以下含义\n{lines}")

    @Tool(
        "image_search",
        description=(
            "按关键词搜索候选图片（例如用户说“搜一下猫的图片”、“来张风景图”）。"
            "仅在用户明确表示想看、想找或想要某类图片时调用；普通聊天提到某事物时不应使用。"
            "工具会返回一张候选图片媒体（30 分钟内同关键词不重复），"
            "如需发送给用户，请在 reply 工具的 attach_pic 中引用本次返回的 media_index。"
        ),
        parameters=[
            ToolParameterInfo(
                name="query",
                param_type=ToolParamType.STRING,
                description="需要搜索的图片关键词",
                required=True,
            ),
        ],
    )
    async def handle_image_search(
        self,
        query: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        tool = "image_search"
        query = _first_string(query, *(kwargs.get(k) for k in ("keyword", "q", "search_query")))
        if not query:
            return _error(tool, "关键词为空，无法搜索图片。")
        try:
            async with self._tool_runtime(tool) as runtime:
                if not runtime.config.actions.image_search_enabled:
                    return _error(tool, "图片搜索功能未启用")
                status, b64, url, mime = await runtime.images.find_unique_image_media(query)
        except Exception as exc:  # noqa: BLE001 - 图片解码器异常可能包含临时文件或来源地址。
            return _failed(tool, exc, "图片搜索暂时不可用，请稍后再试。")
        if status == "ok" and b64 and mime:
            ext = mime.split("/", 1)[-1].replace("jpeg", "jpg") or "jpg"
            item = {
                "content_type": "image",
                "data": b64,
                "mime_type": mime,
                "name": f"image_search.{ext}",
                "description": f"关键词「{query}」的搜索结果图片",
                "metadata": {"source_url": url or ""},
            }
            return _ok(
                tool,
                f"已为「{query}」找到一张候选图片（来源为 {url or '未知'}）。"
                "如需发送给用户，请在 reply 工具的 attach_pic 中填写本次返回的 media_index。",
                content_items=[item],
            )
        if status == "no_results":
            return _error(tool, f"没有找到关于「{query}」的图片。")
        if status == "no_unique":
            return _error(tool, f"最近 30 分钟内已经返回过关于「{query}」的候选图片，暂无不重复的新图。")
        return _error(tool, "已找到候选图片，但未能下载，请稍后重试。")

    @Tool(
        "reverse_image_search",
        description=(
            "以图搜图/识图工具。当聊天中出现不认识的角色、表情包、二创图、梗图、截图、画师作品或物体，"
            "想要查找图片出处、角色身份、网络梗背景或关联网页信息时调用。"
            "可传入聊天图片所在消息的 msg_id（以及可选图片序号 image_index），或直接传入图片链接 image_url。"
            "优先返回 Google Lens 页面上的 AI 概览，也可能只有关联网页。可以根据来源总结，但不要把自己的推断说成 Google 的概览。"
        ),
        parameters=[
            ToolParameterInfo(
                name="msg_id",
                param_type=ToolParamType.STRING,
                description=(
                    "可选：待识别图片所在的上下文消息编号（支持短编号）或工具媒体索引 "
                    "tool_result:<call_id>:<item_index>；与 image_url 二选一。"
                ),
                required=False,
            ),
            ToolParameterInfo(
                name="image_index",
                param_type=ToolParamType.INTEGER,
                description="可选：同一条消息中的图片序号（从 0 开始，默认 0）。",
                required=False,
            ),
            ToolParameterInfo(
                name="image_url",
                param_type=ToolParamType.STRING,
                description="可选：待识别图片的公网 HTTP/HTTPS 链接；与 msg_id 二选一。",
                required=False,
            ),
        ],
    )
    async def handle_reverse_image_search(
        self,
        msg_id: str = "",
        image_index: int = 0,
        image_url: str = "",
        stream_id: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        tool = "reverse_image_search"
        source = _first_string(msg_id, *(kwargs.get(k) for k in ("source_id", "media_index", "message_id")))
        url = _first_string(image_url, kwargs.get("url"), kwargs.get("img_url"))
        if type(image_index) is int and image_index == 0 and "index" in kwargs:
            image_index = kwargs["index"]
        if type(image_index) is not int or image_index < 0:
            return _error(tool, "图片序号必须是非负整数。")
        if source and url:
            return _error(tool, "聊天图片和图片链接只能选一个。")
        if not source and not url:
            return _error(tool, "请提供图片所在的消息编号或图片链接。")
        if url and not is_http_url(url):
            return _error(tool, "请输入有效的公网 HTTP 或 HTTPS 图片链接。")
        stream = _first_string(stream_id)
        if source and not stream:
            return _error(tool, "缺少当前会话信息，无法按消息编号读取图片。")

        try:
            async with self._tool_runtime(tool) as runtime:
                if not runtime.config.reverse_image.enabled:
                    return _error(tool, "以图搜图功能未启用")
                pipeline = runtime.reverse
                if url:
                    return _ok(tool, await pipeline.run(image_url=url))
                payload = await self.ctx.maisaka.context.resolve_image(stream, source, index=image_index)
                if not isinstance(payload, dict) or payload.get("success") is not True:
                    return _error(tool, "无法获取目标图片，请确认消息编号和图片序号。")
                image = payload.get("image")
                if not isinstance(image, dict):
                    return _error(tool, "宿主返回的图片数据无效。")
                image_hash = _first_string(image.get("binary_hash"))
                if image_hash and (cached := pipeline.get_cached_image(image_hash)):
                    return _ok(tool, cached)
                raw_b64 = image.get("binary_data_base64")
                if not isinstance(raw_b64, str) or not raw_b64:
                    return _error(tool, "目标图片数据为空，无法识别。")
                if len(raw_b64) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
                    return _error(tool, "图片超过 15 MiB。")
                request = pipeline.run_from_base64(raw_b64, image_hash)
                del payload, image, raw_b64
                return _ok(tool, await request)
        except ValueError as exc:
            return _failed(tool, exc, "无法读取图片，请检查链接、图片格式和大小。")
        except Exception as exc:  # noqa: BLE001 - 隔离宿主图片解析及第三方识图异常，避免返回原文。
            return _failed(tool, exc, "以图搜图暂时不可用，请稍后再试。")
