from unittest import TestCase
from unittest.mock import patch

from plugins.google_search_plugin import search_engines
from plugins.google_search_plugin.config import ENGINE_LABELS, EnginesSection, SearchBackendSection
from plugins.google_search_plugin.search_engines.registry import ENGINE_SPECS, EngineRegistry


class RegistryTests(TestCase):
    def test_engine_options_and_labels_cover_model(self):
        self.assertEqual(set(ENGINE_SPECS), {*ENGINE_LABELS, "you_contents", "you_images"})
        self.assertEqual(len(ENGINE_LABELS), len(set(ENGINE_LABELS.values())))
        for field in EnginesSection.model_fields:
            self.assertTrue(any(field.startswith(name + "_") for name in ENGINE_SPECS), field)
        for name, spec in ENGINE_SPECS.items():
            with self.subTest(engine=name):
                self.assertIn(f"{name}_enabled", EnginesSection.model_fields)
                self.assertIs(getattr(search_engines, spec.class_name), spec.load())
                self.assertEqual(spec.direct, name in {"anysearch", "exa", "keenable", "webz"})

    def test_config_mapping_does_not_import_or_copy_unrelated_credentials(self):
        with patch("plugins.google_search_plugin.search_engines.registry.import_module") as imported:
            engines = EnginesSection(you_api_keys=["you"], exa_api_keys=["exa"])
            registry = EngineRegistry(engines, SearchBackendSection(user_agents=["test-agent"]))
            for name in ENGINE_SPECS:
                cfg = registry.config_for(name)
                self.assertEqual(tuple(cfg["user_agents"]), ("test-agent",))
                if name.startswith("you"):
                    self.assertEqual(cfg["api_keys"], ("you",))
                    self.assertNotIn("contents_enabled", cfg)
                    self.assertNotIn("force", cfg)
                elif name != "exa":
                    self.assertFalse(cfg.get("api_keys"))
            imported.assert_not_called()
            with self.assertRaises(ValueError):
                registry.config_for("unknown")
