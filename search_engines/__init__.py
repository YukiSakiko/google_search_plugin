"""按需解析公开的引擎类，未启用的引擎不加载额外依赖。"""

from importlib import import_module
import sys

if __name__ == "search_engines":
    # 独立仓库的旧用法也指向同一套类，不再以顶层包名重复加载引擎模块。
    from tools._bootstrap import bootstrap_plugin

    bootstrap_plugin()
    sys.modules[__name__] = import_module("plugins.google_search_plugin.search_engines")
else:
    from .registry import ENGINE_SPECS

    _EXPORTS = {spec.class_name: spec for spec in ENGINE_SPECS.values()}
    __all__ = ["BaseSearchEngine", "SearchResult"] + list(_EXPORTS)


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
