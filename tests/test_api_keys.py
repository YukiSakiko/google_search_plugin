"""Offline regression tests for list-only API key configuration."""

from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch
import os
import unittest

from provider_http import response_context, session_context

from plugins.google_search_plugin.config import EnginesSection, SearchBackendSection
from plugins.google_search_plugin.pipelines.engine_chain import EngineChain
from plugins.google_search_plugin.pipelines.image_search_pipeline import ImageSearchPipeline
from plugins.google_search_plugin.plugin import GoogleSearchPlugin
from plugins.google_search_plugin.search_engines.api_base import JsonApiEngine
from plugins.google_search_plugin.search_engines.base import load_api_keys
from plugins.google_search_plugin.search_engines.registry import ENGINE_SPECS, EngineRegistry

_CLIENTS = {name: client for name, spec in ENGINE_SPECS.items() if issubclass(client := spec.load(), JsonApiEngine)}
_PROVIDERS = {ENGINE_SPECS[name].module for name in _CLIENTS}
_ENV_KEYS = {f"{provider.upper()}_API_KEY": f"ignored-{provider}-env-key" for provider in _PROVIDERS}
_ENV_KEYS["WEBZ_API_TOKEN"] = ""


def _configured_engines() -> EnginesSection:
    return EnginesSection(
        tavily_enabled=True,
        tavily_api_keys=["tavily-first", "tavily-second"],
        anysearch_enabled=True,
        anysearch_api_keys=["anysearch-first", "anysearch-second"],
        exa_enabled=True,
        exa_api_keys=["exa-first", "exa-second"],
        deepseek_enabled=True,
        deepseek_api_keys=["deepseek-first"],
        you_enabled=True,
        you_news_enabled=True,
        you_contents_enabled=True,
        you_images_enabled=True,
        you_api_keys=["you-first", "you-second"],
        webz_enabled=True,
        webz_api_keys=["webz-first", "webz-second"],
        keenable_enabled=True,
        keenable_api_keys=["keenable-first"],
    )


class ApiKeyConfigTests(unittest.TestCase):
    def test_models_only_expose_api_key_lists(self) -> None:
        fields = EnginesSection.model_fields
        self.assertEqual(
            {field.removesuffix("_api_keys") for field in fields if field.endswith("_api_keys")}, _PROVIDERS
        )
        for provider in _PROVIDERS:
            with self.subTest(provider=provider):
                self.assertIn(f"{provider}_api_keys", fields)
                self.assertNotIn(f"{provider}_api_key", fields)
                self.assertEqual(EnginesSection().model_dump()[f"{provider}_api_keys"], [])

    def test_key_lists_are_trimmed_deduplicated_and_do_not_read_other_sources(self) -> None:
        configured = [" first ", "", "second", "first", "  "]
        with patch.dict(os.environ, _ENV_KEYS):
            self.assertEqual(
                load_api_keys({"api_keys": configured, "api_key": "ignored-single-key"}), ["first", "second"]
            )
            self.assertEqual(load_api_keys({"api_key": "ignored-single-key"}), [])
            self.assertEqual(load_api_keys({"api_keys": []}), [])
            self.assertEqual(load_api_keys({}), [])
        self.assertEqual(configured, [" first ", "", "second", "first", "  "])

    def test_all_api_clients_use_only_the_list_and_keep_key_rotation(self) -> None:
        with patch.dict(os.environ, _ENV_KEYS):
            for client_type in _CLIENTS.values():
                with self.subTest(client=client_type.__name__):
                    client = client_type({"api_keys": [" first ", "second", "first"], "api_key": "ignored-single-key"})
                    self.assertEqual(client.api_keys, ["first", "second"])
                    self.assertTrue(client.has_api_keys())
                    attempts = client._iter_api_keys()
                    self.assertCountEqual(attempts, ["first", "second"])
                    self.assertEqual(len(attempts), 2)
                    empty_client = client_type({"api_key": "ignored-single-key"})
                    self.assertFalse(empty_client.has_api_keys())
                    self.assertEqual(empty_client._iter_api_keys(), [])

    def test_registry_uses_the_correct_immutable_key_group_for_all_services(self) -> None:
        engines = _configured_engines()
        registry = EngineRegistry(engines, SearchBackendSection())
        for engine_name in _CLIENTS:
            with self.subTest(engine=engine_name):
                config = registry.config_for(engine_name)
                provider = ENGINE_SPECS[engine_name].module
                expected = getattr(engines, f"{provider}_api_keys")
                self.assertEqual(config.api_keys, tuple(expected))
                self.assertIs(config.api_keys, registry.get_engine(engine_name).config.api_keys)
                self.assertNotIn(expected[0], repr(config))
                self.assertNotIn("api_key", config)
                self.assertNotIn("enabled", config)

    def test_search_and_image_pipelines_share_the_configured_you_keys(self) -> None:
        engines = _configured_engines()
        backend = SearchBackendSection()
        chain = EngineChain(engines, backend)
        images = ImageSearchPipeline(engines_cfg=engines, backend_cfg=backend, engine_chain=chain)
        self.assertEqual(chain.tavily.api_keys, engines.tavily_api_keys)
        self.assertEqual(chain.anysearch.api_keys, engines.anysearch_api_keys)
        self.assertEqual(chain.exa.api_keys, engines.exa_api_keys)
        self.assertEqual(chain.deepseek.api_keys, engines.deepseek_api_keys)
        self.assertEqual(chain.webz.api_keys, engines.webz_api_keys)
        self.assertIs(images._chain.get_engine("you_images"), chain.you_images)
        for client in (chain.you, chain.you_news, chain.you_contents, chain.you_images):
            with self.subTest(client=type(client).__name__):
                self.assertEqual(client.api_keys, engines.you_api_keys)
                self.assertIs(client.config.api_keys, chain.you.config.api_keys)
                self.assertIs(client._api_keys, client.config.api_keys)
                self.assertTrue(client.has_api_keys())


class EmptyApiKeyRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_legacy_keys_do_not_trigger_network_requests(self) -> None:
        config = {"api_key": "ignored-single-key"}
        with (
            patch.dict(os.environ, _ENV_KEYS),
            patch(
                "aiohttp.ClientSession", side_effect=AssertionError("Empty key lists must not issue network requests")
            ),
        ):
            for name, client_type in _CLIENTS.items():
                if not ENGINE_SPECS[name].requires_key:
                    continue
                with self.subTest(client=client_type.__name__):
                    client = client_type(config)
                    if name == "you_images":
                        self.assertEqual(await client.search_images("example", 1), [])
                    elif name == "you_contents":
                        self.assertEqual(await client.fetch_contents(["https://example.com"]), {})
                    else:
                        self.assertEqual(await client.search("example", 1), [])

    async def test_all_json_clients_use_one_deadline_and_only_rotate_key_scoped_failures(self) -> None:
        for name, client_type in _CLIENTS.items():
            for status in (400, 401, 402, 403, 429, 503):
                client = client_type({"api_keys": ["first", "second"]})
                context, session = session_context(response_context(status=status), response_context({"ok": True}))
                with self.subTest(name=name, status=status), patch("aiohttp.ClientSession", return_value=context):
                    data = await client._request_json("https://example.org/", payload={})
                    rotate = status in (401, 402, 403, 429) and not (name == "keenable" and status in (402, 429))
                    self.assertEqual(session.post.call_count, 2 if rotate else 1)
                    self.assertEqual(data, {"ok": True} if rotate else None)
                    for call in session.post.call_args_list:
                        self.assertFalse(call.kwargs["allow_redirects"])
                        self.assertLessEqual(call.kwargs["timeout"].sock_connect, 5)


class LegacyApiKeyMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plugin = GoogleSearchPlugin()

    def test_old_keys_merge_without_duplicates_or_mutating_input(self) -> None:
        raw = self.plugin.build_default_config()
        raw["engines"].update(
            tavily_api_keys=["same-key"],
            tavily_api_key=" same-key ",
            you_api_keys=["existing-key"],
            you_api_key=" added-key ",
            deepseek_api_key="deepseek-old-key",
        )
        snapshot = deepcopy(raw)
        normalized, changed = self.plugin.normalize_plugin_config(raw)
        self.assertTrue(changed)
        self.assertEqual(raw, snapshot)
        self.assertEqual(normalized["engines"]["tavily_api_keys"], ["same-key"])
        self.assertEqual(normalized["engines"]["you_api_keys"], ["existing-key", "added-key"])
        self.assertEqual(normalized["engines"]["deepseek_api_keys"], ["deepseek-old-key"])
        for provider in ("tavily", "you", "deepseek"):
            self.assertNotIn(f"{provider}_api_key", normalized["engines"])

    def test_host_upgrade_template_keeps_old_keys_until_normalization(self) -> None:
        upgrade_template = self.plugin.get_default_config()
        for provider in ("tavily", "you", "deepseek"):
            with self.subTest(provider=provider):
                self.assertEqual(upgrade_template["engines"][f"{provider}_api_key"], "")
                upgrade_template["engines"][f"{provider}_api_key"] = f"{provider}-old-key"
        normalized, changed = self.plugin.normalize_plugin_config(upgrade_template)
        self.assertTrue(changed)
        for provider in ("tavily", "you", "deepseek"):
            self.assertEqual(normalized["engines"][f"{provider}_api_keys"], [f"{provider}-old-key"])
            self.assertNotIn(f"{provider}_api_key", self.plugin.build_default_config()["engines"])

    def test_new_config_and_repeated_normalization_only_contain_lists(self) -> None:
        with patch.dict(os.environ, _ENV_KEYS):
            normalized, _ = self.plugin.normalize_plugin_config(self.plugin.get_default_config())
        self.assertEqual(normalized, self.plugin.build_default_config())
        repeated, changed = self.plugin.normalize_plugin_config(normalized)
        self.assertEqual(repeated, normalized)
        self.assertFalse(changed)

    def test_config_injection_exposes_migrated_keys_not_old_fields(self) -> None:
        raw = self.plugin.build_default_config()
        raw["engines"]["you_api_key"] = "old-you-key"
        self.plugin.set_plugin_config(raw)
        self.assertEqual(self.plugin.config.engines.you_api_keys, ["old-you-key"])
        self.assertNotIn("you_api_key", self.plugin.get_plugin_config_data()["engines"])
        schema = self.plugin.get_webui_config_schema()
        self.assertIn("you_api_keys", schema["sections"]["you"]["fields"])
        self.assertNotIn("you_api_key", schema["sections"]["you"]["fields"])

    def test_invalid_old_key_or_list_type_is_not_silently_discarded(self) -> None:
        for fields in ({"you_api_key": 123}, {"you_api_key": "old-key", "you_api_keys": "not-a-list"}):
            raw = self.plugin.build_default_config()
            raw["engines"].update(fields)
            with self.subTest(fields=tuple(fields)), self.assertRaises(ValueError):
                self.plugin.normalize_plugin_config(raw)


if __name__ == "__main__":
    unittest.main()
