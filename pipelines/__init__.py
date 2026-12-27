"""搜索、网页、搜图、识图和模型总结管线。工具结果由 MaiBot 记录。"""

from importlib import import_module

_EXPORTS = {
    "ContentFetcher": "content_fetcher",
    "EngineChain": "engine_chain",
    "SearchResponse": "engine_chain",
    "ImageSearchPipeline": "image_search_pipeline",
    "LLMRunner": "llm_runner",
    "ReverseImagePipeline": "reverse_image_pipeline",
    "SearchPipeline": "search_pipeline",
    "UrlPipeline": "url_pipeline",
    "ZhihuExtractor": "zhihu_extractor",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> type:
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
