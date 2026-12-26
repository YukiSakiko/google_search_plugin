"""反向搜图公共入口，加载登录脚本或纯图片工具时无需引入网络客户端。"""

from importlib import import_module

_EXPORTS = {
    "BingVisualEngine": "bing_visual",
    "GoogleLensReverseEngine": "google_lens",
    "YandexVisualEngine": "yandex_visual",
    "ReverseImageEngine": "base",
    "ReverseImageMatch": "base",
    "ReverseImageOutput": "base",
    "compute_image_hash": "base",
    "deduplicate_matches": "base",
    "detect_image_mime_and_ext": "base",
    "parse_cookie_header": "base",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    attr = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = attr
    return attr
