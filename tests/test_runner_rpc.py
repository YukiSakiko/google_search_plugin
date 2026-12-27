"""在临时实例和真实 Runner 子进程间验证组件注册、调用、热更新、卸载。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import asyncio
import json
import os
import shutil
import sys
import unittest

from plugins.google_search_plugin.plugin import GoogleSearchPlugin

try:
    from src.plugin_runtime import detect_host_application_version
    from src.plugin_runtime.host.rpc_server import RPCServer
    from src.plugin_runtime.protocol.envelope import RegisterPluginPayload
    from src.plugin_runtime.transport.factory import create_transport_server
except ModuleNotFoundError as exc:
    if exc.name not in {"src", "src.plugin_runtime"}:
        raise
    raise unittest.SkipTest("真实 IPC 测试需在 MaiBot 宿主下运行") from None


PLUGIN_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ID = json.loads((PLUGIN_ROOT / "_manifest.json").read_text(encoding="utf-8"))["id"]


class RunnerRPCTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = TemporaryDirectory(prefix="gsp-runner-")
        self.addCleanup(temp.cleanup)
        self.instance = Path(temp.name)
        plugins = self.instance / "plugins"
        self.root = plugins / "google_search_plugin"
        self.root.mkdir(parents=True)
        # 只复制代码与清单。开发目录中的登录资料、用户 TOML 及备份绝不进入测试实例。
        for module in (*PLUGIN_ROOT.glob("*.py"), PLUGIN_ROOT / "_manifest.json", PLUGIN_ROOT / "requirements.txt"):
            shutil.copyfile(module, self.root / module.name)
        for name in ("core", "pipelines", "search_engines", "translators"):
            for module in (PLUGIN_ROOT / name).rglob("*.py"):
                dest = self.root / module.relative_to(PLUGIN_ROOT)
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(module, dest)

        self.registered = None
        self.capabilities = []
        self.calls = []
        self.ready = asyncio.Event()
        self.unregistered = False
        self.transport = create_transport_server()
        self.server = RPCServer(self.transport)
        for method in (
            "runner.ready",
            "plugin.register_components",
            "plugin.unregister",
            "plugin.bootstrap",
            "cap.call",
        ):
            self.server.register_method(method, self.handle)
        await self.server.start()
        self.addAsyncCleanup(self.server.stop)
        env = {k: v for k, v in os.environ.items() if not k.startswith("MAIBOT_")}
        host = Path(sys.modules["src.plugin_runtime"].__file__).resolve().parents[2]
        env.update(
            MAIBOT_INSTANCE_DIR=str(self.instance),
            MAIBOT_HOST_VERSION=detect_host_application_version(),
            MAIBOT_PLUGIN_DIRS=str(plugins),
            MAIBOT_IPC_ADDRESS=self.transport.get_address(),
            MAIBOT_SESSION_TOKEN=self.server.session_token,
            MAIBOT_RUNNER_GROUP="external",
            PYTHONPATH=str(host),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUTF8="1",
        )
        self.process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "src.plugin_runtime.runner.runner_main",
            cwd=self.instance,
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self.addAsyncCleanup(self.stop_runner)
        await asyncio.wait_for(self.ready.wait(), 25)
        self.assertEqual(self.loaded, [PLUGIN_ID], self.failures)
        self.assertIsNotNone(self.registered)
        self.config_path = self.root / "config.toml"
        self.original_config = self.config_path.read_bytes()

    async def stop_runner(self):
        if self.process.returncode is not None:
            return
        try:
            if self.server.is_connected:
                await self.server.send_request("plugin.shutdown", timeout_ms=8000)
            await asyncio.wait_for(self.process.wait(), 8)
        finally:
            if self.process.returncode is None:
                self.process.kill()
                await self.process.wait()

    async def handle(self, envelope):
        payload = envelope.payload
        result = {}
        if envelope.method == "runner.ready":
            self.loaded = payload.get("loaded_plugins", [])
            self.failures = payload.get("failed_plugin_reasons", {})
            self.ready.set()
        elif envelope.method == "plugin.bootstrap":
            self.capabilities = payload.get("capabilities_required", [])
        elif envelope.method == "plugin.register_components":
            self.registered = RegisterPluginPayload.model_validate(payload)
            result = {"accepted": True}
        elif envelope.method == "plugin.unregister":
            self.unregistered = True
        elif envelope.method == "cap.call":
            capability = payload["capability"]
            self.calls.append(capability)
            result = {"result": await self.capability(capability, payload["args"], envelope.timeout_ms)}
        return envelope.make_response(payload=result)

    async def capability(self, name, args, timeout):
        if name in ("component.enable", "component.disable"):
            return {"success": True}
        self.fail(f"测试拒绝未声明的宿主能力 {name}")

    async def configure(self, config):
        response = await self.server.send_request(
            "plugin.config_updated",
            PLUGIN_ID,
            {
                "plugin_id": PLUGIN_ID,
                "config_scope": "self",
                "config_version": config["plugin"]["config_version"],
                "config_data": config,
            },
        )
        self.assertTrue(response.payload["acknowledged"])
        self.assertEqual(self.config_path.read_bytes(), self.original_config)

    async def invoke(self, name: str, **params):
        method = "plugin.invoke_command" if name == "google_search_status" else "plugin.invoke_tool"
        response = await self.server.send_request(
            method, PLUGIN_ID, {"component_name": name, "args": params}, timeout_ms=90_000
        )
        self.assertTrue(response.payload["success"])
        return response.payload["result"]

    async def test_real_registration_switch_and_shutdown(self):
        components = {c.name: c for c in self.registered.components}
        self.assertEqual(
            set(components),
            {"web_search", "image_search", "reverse_image_search", "abbreviation_translate", "google_search_status"},
        )
        self.assertFalse(components["image_search"].metadata["enabled"])
        self.assertEqual(components["image_search"].metadata["timeout_ms"], 30_000)
        self.assertIn("llm.generate", self.capabilities)
        self.assertEqual(set(self.registered.config_reload_subscriptions), {"bot", "model"})
        config = GoogleSearchPlugin.build_default_config()
        config["search_backend"]["engine_order"] = []
        config["translation"]["enabled"] = False
        await self.configure(config)
        status, text, block = await self.invoke("google_search_status")
        self.assertTrue(status and block)
        self.assertIn("不发起网页搜索", text)
        self.assertIn("缩写翻译: 未启用", text)
        self.assertEqual(self.calls, ["component.disable"])
        result = await self.invoke("web_search", question="unavailable")
        self.assertIn("没有找到", result["content"])
        self.assertFalse((await self.invoke("abbreviation_translate", term="test"))["success"])
        self.assertFalse((await self.invoke("image_search", query="test"))["success"])
        self.assertFalse((await self.invoke("reverse_image_search", image_index=-1, msg_id="1"))["success"])
        self.assertEqual(self.calls, ["component.disable"])
        await self.stop_runner()
        self.assertTrue(self.unregistered)
        self.assertEqual(self.process.returncode, 0)
