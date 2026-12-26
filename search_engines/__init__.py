"""按需解析公开的引擎类，未启用的引擎不加载额外依赖。"""

from .registry import ENGINE_SPECS

_EXPORTS = {spec.class_name: spec for spec in ENGINE_SPECS.values()}
__all__ = ["BaseSearchEngine", "SearchResult", *_EXPORTS]


def __getattr__(name: str) -> type:
    if name in _EXPORTS:
        value = _EXPORTS[name].load()
    elif name in {"BaseSearchEngine", "SearchResult"}:
        from . import base

        value = getattr(base, name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
