"""使检出的插件也能以 Runner 使用的包名运行测试和诊断脚本。"""

from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys


def _namespace(name: str, path: Path) -> None:
    if name in sys.modules:
        return
    spec = ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(path)]
    sys.modules[name] = module_from_spec(spec)


def bootstrap_plugin(root: Path | None = None) -> None:
    root = root.resolve() if root is not None else Path(__file__).resolve().parents[1]
    host = root.parent.parent
    if root.parent.name == "plugins" and (host / "src" / "plugin_runtime").is_dir():
        if str(host) not in sys.path:
            sys.path.insert(0, str(host))
        if root.name == "google_search_plugin":
            return

    # 独立 checkout 可以使用任意目录名，不再把 search_engines 当顶层包导入两遍。
    _namespace("plugins", root.parent)
    _namespace("plugins.google_search_plugin", root)
    sys.modules["plugins"].google_search_plugin = sys.modules["plugins.google_search_plugin"]
