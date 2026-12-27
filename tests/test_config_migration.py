from copy import deepcopy
import unittest

from plugins.google_search_plugin.config import EnginesSection, GoogleSearchPluginConfig, SearchBackendSection
from plugins.google_search_plugin.config_migration import build_legacy_upgrade_template, migrate_raw_config
from plugins.google_search_plugin.plugin import GoogleSearchPlugin


class ConfigMigrationTests(unittest.TestCase):
    def test_anysearch_parsed_options_follow_edits_and_copied_snapshots(self):
        engines = EnginesSection(anysearch_params='{"n":1}')
        self.assertEqual(engines.anysearch_params_dict, {"n": 1})
        engines.anysearch_params = '{"n":2}'
        self.assertEqual(engines.anysearch_params_dict, {"n": 2})
        snapshot = engines.model_copy(deep=True, update={"anysearch_params": '{"n":3}'})
        self.assertEqual(snapshot.anysearch_params_dict, {"n": 3})
        self.assertEqual(engines.anysearch_params_dict, {"n": 2})
        for invalid in ("[]", "malformed", "null"):
            with self.assertRaises(ValueError):
                engines.anysearch_params = invalid
            self.assertEqual(engines.anysearch_params, '{"n":2}')
            self.assertEqual(engines.anysearch_params_dict, {"n": 2})
        engines.anysearch_params = ""
        self.assertEqual(engines.anysearch_params_dict, {})
        self.assertNotIn("_parsed_params", engines.model_dump())

    def test_unknown_legacy_default_does_not_override_user_order(self):
        for value in (None, "", "unknown", ["not a name"]):
            with self.subTest(value=value), self.assertLogs(level="WARNING"):
                self.assertEqual(SearchBackendSection(default_engine=value).engine_ids[0], "bing")
                backend = SearchBackendSection(default_engine=value, engine_order=["exa"])
                self.assertEqual(backend.engine_ids, ["exa"])
                self.assertEqual(backend.default_engine, "bing")

    def test_migration_is_idempotent_and_preserves_explicit_empty_order(self):
        for order, expected in (([], []), (["exa", "Google"], [{"engine": "Exa"}, {"engine": "Google"}])):
            raw = {
                "engines": {"you_api_key": None, "tavily_api_key": "old", "anysearch_zone": ""},
                "search_backend": {"default_engine": "exa", "engine_order": order},
            }
            snapshot = deepcopy(raw)
            upgraded, changed = migrate_raw_config(raw)
            self.assertTrue(changed)
            self.assertEqual(raw, snapshot)
            self.assertEqual(upgraded["engines"], {"tavily_api_keys": ["old"], "anysearch_zone": "auto"})
            self.assertEqual(upgraded["search_backend"]["engine_order"], expected)
            self.assertEqual(migrate_raw_config(upgraded), (upgraded, False))

    def test_template_only_changes_legacy_instance_defaults(self):
        defaults = GoogleSearchPlugin.build_default_config()
        snapshot = deepcopy(defaults)
        template = build_legacy_upgrade_template(defaults)
        self.assertEqual(defaults, snapshot)
        self.assertEqual(GoogleSearchPluginConfig.model_validate(defaults).model_dump(), defaults)
        self.assertNotIn("tavily_api_key", defaults["engines"])
        template["engines"]["tavily_api_key"] = "from-legacy"
        template["search_backend"]["default_engine"] = "google"
        migrated, changed = GoogleSearchPlugin().normalize_plugin_config(template)
        self.assertTrue(changed)
        self.assertEqual(migrated["engines"]["tavily_api_keys"], ["from-legacy"])
        self.assertEqual(migrated["search_backend"]["engine_order"][0], {"engine": "Google"})
        self.assertEqual(migrate_raw_config(defaults), (defaults, False))
