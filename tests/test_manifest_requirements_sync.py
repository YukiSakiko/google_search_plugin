import json
from pathlib import Path
import unittest

from plugins.google_search_plugin.config import GoogleSearchPluginConfig

ROOT = Path(__file__).resolve().parents[1]


class ManifestTests(unittest.TestCase):
    def test_dependencies_and_versions_match_install_instructions(self):
        manifest = json.loads((ROOT / "_manifest.json").read_text(encoding="utf-8"))
        entries = manifest["dependencies"]
        self.assertTrue(all(item["type"] == "python_package" for item in entries))
        declared = [item["name"] + item["version_spec"] for item in entries]
        required = [line.strip() for line in (ROOT / "requirements.txt").read_text().splitlines() if line.strip()]
        self.assertCountEqual(declared, required)
        self.assertEqual(len({item["name"] for item in entries}), len(entries))
        self.assertEqual(manifest["version"], GoogleSearchPluginConfig().plugin.version)
        self.assertIn("playwright", {item["name"] for item in entries})

    def test_plugin_identity_and_minimal_capabilities(self):
        manifest = json.loads((ROOT / "_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["id"], "xxxxx7258.google-search-plugin")
        self.assertEqual(manifest["i18n"]["default_locale"], "zh-CN")
        self.assertCountEqual(
            manifest["capabilities"],
            [
                "llm.generate",
                "config.get",
                "send.text",
                "component.enable",
                "component.disable",
                "maisaka.context.resolve_image",
            ],
        )
