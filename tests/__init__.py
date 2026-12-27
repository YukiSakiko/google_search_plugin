"""直接执行 python -m unittest tests/... 时同样按宿主包名加载。"""

from pathlib import Path
import sys

from tools._bootstrap import bootstrap_plugin

bootstrap_plugin()
_here = Path(__file__).resolve().parent
for path in (_here, _here.parent / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
