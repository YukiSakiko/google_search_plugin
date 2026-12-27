"""以独立进程验证旧版公开导入入口，不借用 pytest 的 sys.path。"""

from pathlib import Path
import os
import subprocess
import sys
import unittest


class StandaloneImportTests(unittest.TestCase):
    def test_engine_exports_are_lazy_and_share_plugin_classes(self):
        script = """
import sys
import search_engines
from search_engines import BingEngine, DuckDuckGoEngine
from plugins.google_search_plugin import search_engines as canonical
from plugins.google_search_plugin import pipelines
from plugins.google_search_plugin.pipelines import SearchPipeline
from plugins.google_search_plugin.pipelines.search_pipeline import SearchPipeline as Direct
assert canonical is search_engines
assert SearchPipeline is Direct
assert all(getattr(pipelines, name) for name in pipelines.__all__)
assert canonical.BingEngine is BingEngine
assert canonical.DuckDuckGoEngine is DuckDuckGoEngine
assert not set(sys.modules).intersection({'curl_cffi', 'ddgs', 'playwright'})
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            capture_output=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
