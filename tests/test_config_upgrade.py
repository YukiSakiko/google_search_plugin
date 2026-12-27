"""Exercise actual Runner configuration persistence using disposable TOML files."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import json
import sys
import tomllib
import unittest

import tomlkit

from plugins.google_search_plugin.config import ENGINE_LABELS, LEGACY_ENGINE_ORDER
from plugins.google_search_plugin.plugin import GoogleSearchPlugin

# Import the real Runner without initializing the host's global file logging.
_HOST_LOGGER = ModuleType("src.common.logger")
_HOST_LOGGER.get_logger = Mock(return_value=Mock(name="config_test_host_logger"))
_HOST_LOGGER.get_console_handler = Mock()
_HOST_LOGGER.initialize_logging = Mock()
try:
    with patch.dict(sys.modules, {"src.common.logger": _HOST_LOGGER}):
        from src.plugin_runtime.runner.runner_main import PluginRunner, rebuild_plugin_config_data
except ModuleNotFoundError as exc:
    if exc.name not in {"src", "src.plugin_runtime"}:
        raise
    raise unittest.SkipTest("配置写盘集成测试需在 MaiBot 宿主下运行") from None

_NEW_ENGINE_DEFAULTS = {
    "anysearch_enabled": True,
    "anysearch_api_keys": [],
    "exa_enabled": False,
    "exa_api_keys": [],
    "exa_search_type": "auto",
}

_WEBZ_DEFAULTS = {
    "webz_enabled": False,
    "webz_api_keys": [],
    "webz_days": 30,
    "webz_language": "",
    "webz_country": "",
    "webz_sentiment": "auto",
    "webz_domains": [],
    "webz_tickers": [],
}


class RunnerConfigUpgradeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = TemporaryDirectory(prefix="search-config-upgrade-")
        self.addCleanup(self.directory.cleanup)
        self.config_path = Path(self.directory.name) / "config.toml"
        self.plugin = GoogleSearchPlugin()
        # Configuration application does not need a live RPC client or Runner loop.
        self.runner = PluginRunner.__new__(PluginRunner)
        self.meta = SimpleNamespace(
            plugin_id="google_search_config_test",
            plugin_dir=self.directory.name,
            instance=self.plugin,
        )

    def previous_engine_config(self) -> dict:
        config = self.plugin.build_default_config()
        config["search_backend"].pop("engine_order", None)
        for name in tuple(config["engines"]):
            if name.startswith(("anysearch_", "exa_")):
                config["engines"].pop(name)
        config["search_backend"].update(default_engine="tavily", timeout=37)
        config["engines"].update(
            tavily_enabled=True,
            tavily_api_keys=["fixture-only-key"],
            you_api_keys=["fixture-only-you-key"],
            deepseek_api_keys=["fixture-only-deepseek-key"],
        )
        return config

    def write_fixture(self, config: dict) -> bytes:
        self.config_path.write_text(
            "# Preserve this user comment.\n" + tomlkit.dumps(config),
            encoding="utf-8",
            newline="\n",
        )
        return self.config_path.read_bytes()

    def read_persisted_config(self) -> dict:
        with self.config_path.open("rb") as handle:
            return tomllib.load(handle)

    def assert_new_engine_defaults(self, config: dict) -> None:
        defaults = {
            name: value
            for name, value in self.plugin.build_default_config()["engines"].items()
            if name.startswith(("anysearch_", "exa_"))
        }
        self.assertGreaterEqual(defaults.keys(), _NEW_ENGINE_DEFAULTS.keys())
        for name, expected in _NEW_ENGINE_DEFAULTS.items():
            self.assertEqual(defaults[name], expected)
        for name, expected in defaults.items():
            with self.subTest(field=name):
                self.assertEqual(config["engines"][name], expected)

    def assert_user_values_preserved(self, config: dict) -> None:
        self.assertEqual(config["search_backend"]["default_engine"], "tavily")
        self.assertEqual(config["search_backend"]["timeout"], 37)
        self.assertTrue(config["engines"]["tavily_enabled"])
        self.assertEqual(config["engines"]["tavily_api_keys"], ["fixture-only-key"])
        self.assertEqual(config["engines"]["you_api_keys"], ["fixture-only-you-key"])
        self.assertEqual(config["engines"]["deepseek_api_keys"], ["fixture-only-deepseek-key"])

    def test_new_install_creates_and_persists_the_current_defaults(self) -> None:
        self.assertFalse(self.config_path.exists())
        normalized = self.runner._apply_plugin_config(self.meta)
        self.assertTrue(self.config_path.exists())
        persisted = self.read_persisted_config()
        self.assertEqual(persisted, normalized)
        self.assertEqual(persisted, self.plugin.build_default_config())
        self.assert_new_engine_defaults(persisted)
        self.assertEqual(self.plugin.get_plugin_config_data(), persisted)

    def test_legacy_empty_anysearch_zone_is_upgraded_and_persisted_as_auto(self) -> None:
        raw = self.plugin.build_default_config()
        raw["plugin"]["config_version"] = "4.2.0"
        raw["engines"].update(anysearch_zone="", anysearch_enabled=True)
        self.write_fixture(raw)
        normalized = self.runner._apply_plugin_config(self.meta)
        persisted = self.read_persisted_config()
        self.assertEqual(persisted, normalized)
        self.assertEqual(persisted["engines"]["anysearch_zone"], "auto")
        self.assertTrue(persisted["engines"]["anysearch_enabled"])
        self.assertEqual(
            persisted["plugin"]["config_version"], self.plugin.build_default_config()["plugin"]["config_version"]
        )

    def test_430_upgrade_writes_keenable_defaults_and_keeps_existing_settings(self) -> None:
        self.assert_engine_upgrade(
            "4.1.1",
            "4.3.0",
            "exa",
            {
                "keenable_enabled": False,
                "keenable_api_keys": [],
                "keenable_published_after": "",
                **_WEBZ_DEFAULTS,
            },
        )

    def test_440_upgrade_writes_webz_defaults_and_keeps_existing_settings(self) -> None:
        self.assert_engine_upgrade("4.2.2", "4.4.0", "keenable", _WEBZ_DEFAULTS)

    def test_450_upgrade_preserves_the_previous_search_order(self) -> None:
        self.assert_engine_upgrade("4.2.3", "4.5.0", "webz", {})

    def test_460_upgrade_converts_string_list_to_rows_and_preserves_an_empty_order(self) -> None:
        for previous, expected in (
            (["webz", "sogou", "you_news"], [{"engine": "Webz.io"}, {"engine": "搜狗"}, {"engine": "You 新闻"}]),
            ([], []),
        ):
            with self.subTest(previous=previous):
                raw = self.plugin.build_default_config()
                raw["plugin"]["config_version"] = "4.6.0"
                raw["search_backend"].update(default_engine="exa", engine_order=previous, max_results=23)
                self.write_fixture(raw)
                normalized = self.runner._apply_plugin_config(self.meta)
                self.assertEqual(self.read_persisted_config(), normalized)
                self.assertEqual(
                    normalized["plugin"]["config_version"], self.plugin.build_default_config()["plugin"]["config_version"]
                )
                self.assertEqual(normalized["search_backend"], {**raw["search_backend"], "engine_order": expected})
                self.assertEqual(self.plugin.config.search_backend.engine_ids, previous)
                self.assertIn("# Preserve this user comment.", self.config_path.read_text(encoding="utf-8"))

    def test_470_upgrade_does_not_enable_parallel_requests_or_trust_proxy_dns(self) -> None:
        current = self.plugin.build_default_config()
        before = deepcopy(current)
        before["plugin"]["config_version"] = "4.7.0"
        for key in ("parallel_fallback", "strict_proxy_pinning", "prefer_tavily_answer", "max_total_direct_chars"):
            del before["search_backend"][key]
        del before["reverse_image"]["parallel_fallback"]
        before["search_backend"]["engine_order"] = [{"engine": "Webz.io"}, {"engine": "Exa"}]
        before["engines"]["webz_api_keys"] = ["preserve-this-key"]
        self.write_fixture(before)
        upgraded = self.runner._apply_plugin_config(self.meta)
        self.assertEqual(upgraded, self.read_persisted_config())
        self.assertEqual(upgraded["search_backend"]["engine_order"], before["search_backend"]["engine_order"])
        self.assertEqual(upgraded["engines"]["webz_api_keys"], ["preserve-this-key"])
        self.assertTrue(upgraded["search_backend"]["strict_proxy_pinning"])
        self.assertFalse(upgraded["search_backend"]["parallel_fallback"])
        self.assertFalse(upgraded["reverse_image"]["parallel_fallback"])
        self.assertFalse(upgraded["search_backend"]["prefer_tavily_answer"])
        self.assertEqual(upgraded["search_backend"]["max_total_direct_chars"], 24_000)
        self.assertIn("# Preserve this user comment.", self.config_path.read_text(encoding="utf-8"))

    def test_old_runner_rebuild_preserves_missing_and_explicit_orders(self) -> None:
        defaults = self.plugin.build_default_config()
        bing_first = "bing deepseek tavily webz anysearch exa keenable you you_news google duckduckgo sogou".split()
        exa_first = "exa deepseek tavily webz anysearch keenable you you_news google bing duckduckgo sogou".split()
        cases = ((None, exa_first), (bing_first, bing_first), (["bing", "sogou"], ["bing", "sogou"]), ([], []))
        for order, expected in cases:
            with self.subTest(order=order):
                raw = deepcopy(defaults)
                raw["plugin"]["config_version"] = "4.5.0"
                raw["search_backend"]["default_engine"] = "exa"
                if order is None:
                    del raw["search_backend"]["engine_order"]
                else:
                    raw["search_backend"]["engine_order"] = order
                rebuilt = rebuild_plugin_config_data(self.plugin.get_default_config(), raw)
                normalized, _ = self.plugin.normalize_plugin_config(rebuilt)
                expected_rows = [{"engine": ENGINE_LABELS[engine]} for engine in expected]
                self.assertEqual(normalized["search_backend"]["engine_order"], expected_rows)

    def assert_engine_upgrade(
        self, old_version: str, old_config_version: str, default_engine: str, new_fields: dict
    ) -> None:
        raw = self.plugin.build_default_config()
        current_metadata = raw["plugin"].copy()
        raw["plugin"].update(version=old_version, config_version=old_config_version, enabled=False)
        engines = raw["engines"]
        for field in new_fields:
            del engines[field]
        engines.update(anysearch_enabled=False, exa_enabled=True)
        engines[f"{default_engine}_enabled"] = True
        if "keenable_enabled" in engines:
            engines.update(keenable_enabled=True, keenable_published_after="7d")
        for field in engines:
            if field.endswith("_api_keys"):
                engines[field] = [f"fixture-{field}-1", f"fixture-{field}-2"]
        raw["search_backend"].update(default_engine=default_engine, max_results=23)
        raw["search_backend"].pop("engine_order", None)
        raw["models"]["temperature"] = 0.2
        self.write_fixture(raw)

        normalized = self.runner._apply_plugin_config(self.meta)
        persisted = self.read_persisted_config()
        self.assertEqual(persisted, normalized)
        self.assertEqual(persisted["plugin"]["config_version"], current_metadata["config_version"])
        self.assertEqual(persisted["plugin"]["version"], current_metadata["version"])
        self.assertFalse(persisted["plugin"]["enabled"])
        expected_ids = [default_engine, *(engine for engine in LEGACY_ENGINE_ORDER if engine != default_engine)]
        expected_order = [{"engine": ENGINE_LABELS[engine]} for engine in expected_ids]
        self.assertEqual(persisted["search_backend"], {**raw["search_backend"], "engine_order": expected_order})
        for section in raw.keys() - {"plugin", "search_backend", "engines"}:
            with self.subTest(section=section):
                self.assertEqual(persisted[section], raw[section])
        expected_engines = {**engines, **new_fields}
        for field, value in expected_engines.items():
            with self.subTest(field=field):
                self.assertEqual(persisted["engines"][field], value)
        self.assertIn("# Preserve this user comment.", self.config_path.read_text(encoding="utf-8"))
        with patch.object(PluginRunner, "_save_plugin_config", wraps=PluginRunner._save_plugin_config) as save:
            self.runner._apply_plugin_config(self.meta)
        save.assert_not_called()

    def test_same_version_missing_fields_are_filled_in_memory_but_not_persisted(self) -> None:
        raw = self.previous_engine_config()
        original_bytes = self.write_fixture(raw)
        normalization = self.runner._normalize_plugin_config(
            self.plugin,
            raw,
            suppress_errors=False,
            enforce_version=True,
        )
        self.assertTrue(normalization.changed)
        self.assertFalse(normalization.should_persist)
        with patch.object(PluginRunner, "_save_plugin_config", wraps=PluginRunner._save_plugin_config) as save:
            normalized = self.runner._apply_plugin_config(self.meta)
        save.assert_not_called()
        self.assert_new_engine_defaults(normalized)
        self.assert_user_values_preserved(normalized)
        self.assertEqual(self.config_path.read_bytes(), original_bytes)
        self.assertEqual(self.read_persisted_config(), raw)
        self.assertEqual(self.plugin.get_plugin_config_data(), normalized)

    def test_older_version_rebuilds_and_persists_defaults_preserving_user_values_and_comments(self) -> None:
        for previous_version in ("4.1.0", "4.0.0"):
            with self.subTest(previous_version=previous_version):
                raw = self.previous_engine_config()
                raw["plugin"]["config_version"] = previous_version
                snapshot = deepcopy(raw)
                self.write_fixture(raw)
                normalization = self.runner._normalize_plugin_config(
                    self.plugin,
                    raw,
                    suppress_errors=False,
                    enforce_version=True,
                )
                self.assertTrue(normalization.changed)
                self.assertTrue(normalization.should_persist)
                normalized = self.runner._apply_plugin_config(self.meta)
                persisted = self.read_persisted_config()
                self.assertEqual(raw, snapshot)
                self.assertEqual(persisted, normalized)
                self.assert_new_engine_defaults(persisted)
                self.assert_user_values_preserved(persisted)
                self.assertEqual(
                    persisted["plugin"]["config_version"],
                    self.plugin.build_default_config()["plugin"]["config_version"],
                )
                self.assertIn("# Preserve this user comment.", self.config_path.read_text(encoding="utf-8"))

    def test_version_upgrade_preserves_and_migrates_legacy_single_keys_before_rewriting(self) -> None:
        raw = self.previous_engine_config()
        raw["plugin"]["config_version"] = "4.1.0"
        for provider in ("tavily", "you", "deepseek"):
            raw["engines"][f"{provider}_api_key"] = raw["engines"].pop(f"{provider}_api_keys")[0]
        self.write_fixture(raw)
        normalized = self.runner._apply_plugin_config(self.meta)
        persisted = self.read_persisted_config()
        self.assertEqual(persisted, normalized)
        # 当前 Runner 迁移后会再次按兼容模板补齐空字段，旧密钥只能出现在列表中。
        runtime = self.plugin.get_plugin_config_data()
        contents = self.config_path.read_text(encoding="utf-8")
        for provider in ("tavily", "you", "deepseek"):
            self.assertEqual(persisted["engines"].get(f"{provider}_api_key", ""), "")
            self.assertNotIn(f"{provider}_api_key", runtime["engines"])
            self.assertEqual(contents.count(raw["engines"][f"{provider}_api_key"]), 1)
        self.assertIn("# Preserve this user comment.", contents)
        self.assert_user_values_preserved(persisted)
        self.assert_user_values_preserved(runtime)
        self.assert_new_engine_defaults(persisted)

    def test_omitted_lens_wait_uses_default_without_rewriting_user_config(self) -> None:
        raw = self.plugin.build_default_config()
        raw["reverse_image"].pop("google_lens_overview_wait_seconds")
        raw["reverse_image"]["google_lens_browser_channel"] = "msedge"
        original = self.write_fixture(raw)
        config = self.runner._apply_plugin_config(self.meta)
        self.assertEqual(config["reverse_image"]["google_lens_overview_wait_seconds"], 6)
        self.assertEqual(config["reverse_image"]["google_lens_browser_channel"], "msedge")
        self.assertEqual(self.config_path.read_bytes(), original)

    def test_complete_current_config_is_not_rewritten_on_load(self) -> None:
        raw = self.plugin.build_default_config()
        original_bytes = self.write_fixture(raw)
        with patch.object(PluginRunner, "_save_plugin_config", wraps=PluginRunner._save_plugin_config) as save:
            normalized = self.runner._apply_plugin_config(self.meta)
        save.assert_not_called()
        self.assertEqual(normalized, raw)
        self.assertEqual(self.config_path.read_bytes(), original_bytes)

    def test_version_upgrade_keeps_anysearch_parameter_json_as_an_editable_string(self) -> None:
        raw = self.previous_engine_config()
        raw["plugin"]["config_version"] = "4.1.0"
        parameter_json = '{ "library": "golang", "version": "1.22", "paths": ["fmt", "net/http"] }'
        raw["engines"]["anysearch_params"] = "  " + parameter_json + "  "
        self.write_fixture(raw)
        normalized = self.runner._apply_plugin_config(self.meta)
        persisted = self.read_persisted_config()
        self.assertEqual(persisted, normalized)
        self.assert_user_values_preserved(persisted)
        self.assertIsInstance(persisted["engines"]["anysearch_params"], str)
        self.assertEqual(persisted["engines"]["anysearch_params"], parameter_json)
        self.assertEqual(json.loads(persisted["engines"]["anysearch_params"]), json.loads(parameter_json))

    def test_invalid_anysearch_parameters_are_rejected_without_changing_the_file(self) -> None:
        for invalid_json in ("[]", "null", "42", "invalid", '{"library":'):
            with self.subTest(invalid_json=invalid_json):
                raw = self.previous_engine_config()
                raw["plugin"]["config_version"] = "4.1.0"
                raw["engines"]["anysearch_params"] = invalid_json
                original_bytes = self.write_fixture(raw)
                with self.assertRaises(ValueError):
                    self.runner._apply_plugin_config(self.meta)
                self.assertEqual(self.config_path.read_bytes(), original_bytes)

    def test_versionless_legacy_config_is_rejected_before_migration_and_left_unchanged(self) -> None:
        for metadata in (None, {"version": "4.0.0"}, {"config_version": ""}):
            with self.subTest(metadata=metadata):
                raw = self.previous_engine_config()
                if metadata is None:
                    raw.pop("plugin")
                else:
                    raw["plugin"] = metadata
                original_bytes = self.write_fixture(raw)
                normalization = self.runner._normalize_plugin_config(self.plugin, raw, suppress_errors=True)
                self.assertIn("config_version", normalization.config_error)
                self.assertFalse(normalization.should_persist)
                with self.assertRaisesRegex(ValueError, "config_version"):
                    self.runner._apply_plugin_config(self.meta)
                self.assertEqual(self.config_path.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
