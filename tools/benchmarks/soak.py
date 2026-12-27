"""Tier C · 隔离的 200 次混合调用与 10 次运行时替换。需要 psutil 和本机 Chromium。"""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit
import asyncio
import gc
import os
import threading

from aiohttp import web
from aiohttp.test_utils import TestServer
import psutil

from plugins.google_search_plugin.pipelines import content_fetcher, image_search_pipeline, public_fetch
from plugins.google_search_plugin.pipelines.engine_chain import SearchResponse
from plugins.google_search_plugin.plugin import GoogleSearchPlugin
from plugins.google_search_plugin.search_engines.base import SearchResult

from . import stats
from .faults import _png


def snapshot():
    gc.collect()
    proc = psutil.Process()
    children = proc.children(recursive=True)
    files = len(proc.open_files())
    sockets = len(proc.net_connections())
    return {
        "rss_bytes": proc.memory_info().rss,
        "handles" if os.name == "nt" else "fds": proc.num_handles() if os.name == "nt" else proc.num_fds(),
        "open_files": files,
        "sockets": sockets,
        "threads": threading.active_count(),
        "native_threads": proc.num_threads(),
        "children": len(children),
        "browsers": sum(
            p.is_running() and any(name in p.name().lower() for name in ("chrome", "edge", "chromium"))
            for p in children
        ),
    }


async def run(args):
    results = await cycle(args)
    if args.cycles > 1:
        results["repeat"] = [await cycle(args) for _ in range(args.cycles - 1)]
    return results


async def cycle(args):
    if args.legacy:
        raise ValueError("长稳测试使用 4.3.1 起的运行时接口")
    png = _png()
    served = Counter()

    async def handler(request):
        key = request.match_info["name"]
        served[key] += 1
        if key == "translation":
            return web.json_response([{"name": "fixture", "trans": ["ok"]}])
        if key == "image":
            return web.Response(body=png, content_type="image/png")
        return web.Response(text="<article><p>test</p><p>body</p></article>", content_type="text/html")

    app = web.Application()
    app.router.add_route("*", "/{name}", handler)
    await asyncio.to_thread(lambda: None)
    # 记录实际空载、热态、重载后和卸载后的计数，不把预热新增的连接当成泄漏。
    measurements = {"idle": snapshot()}
    with TemporaryDirectory(prefix="search-bench-", ignore_cleanup_errors=True) as tmp:
        async with TestServer(app, host="127.0.0.1") as server:
            plugin = GoogleSearchPlugin()
            plugin._set_context(SimpleNamespace(paths=SimpleNamespace(data_dir=Path(tmp))))
            raw = plugin.build_default_config()
            raw["reverse_image"].update(
                google_lens_profile_dir=str(Path(tmp) / "profile"),
                google_lens_enabled=True,
                google_lens_overview_wait_seconds=0,
                yandex_enabled=False,
                bing_enabled=False,
                fetch_content=False,
            )
            plugin.set_plugin_config(raw)
            try:
                await plugin.on_load()
                results = await _exercise(plugin, raw, server, measurements, png)
            finally:
                await plugin.on_unload()
            assert plugin._runtime is None

    await asyncio.sleep(0.5)
    measurements["unloaded"] = snapshot()

    def delta(new, old):
        return {k: measurements[new][k] - v for k, v in measurements[old].items()}

    return {
        **results,
        "requests": dict(served),
        "resources": measurements,
        "steady_delta": delta("after", "warm"),
        "final_delta": delta("unloaded", "idle"),
    }


async def _exercise(plugin, raw, server, measurements, png):
    runtime = plugin._runtime
    session = runtime.transport.session()
    runtime.translator.api_url = str(server.make_url("/translation"))
    lens = runtime.reverse.google_lens
    ctx = await lens._ensure_context()

    async def upload(*_args, **_kwargs):
        return "https://lens-bench.invalid/result", ""

    async def serve_route(route):
        await route.fulfill(body='<a href="https://example.org/match">Result only</a>', content_type="text/html")

    lens._upload_for_vsrid_url = upload
    await ctx.route("**/*", serve_route)

    async def local(target, **kwargs):
        path = "/image" if urlsplit(target).path.startswith("/image/") else "/page"
        async with session.get(server.make_url(path), allow_redirects=False) as r:
            data = await public_fetch._read_body(r, kwargs["max_bytes"], kwargs.get("image_only", False))
            return public_fetch.PublicResource(data, r.content_type, r.charset)

    async def search(query, *_args, **_kwargs):
        async with session.get(server.make_url("/search")) as r:
            await r.read()
        return SearchResponse([SearchResult("Title", "https://example.org", query, content=query)], "exa")

    async def generate(prompt):
        assert "body" in prompt
        return "summary"

    runtime.chain.search_with_fallback = search
    durations = []

    async def group(index):
        current = plugin._runtime
        current.url._llm.generate = generate
        assert current.reverse.google_lens is lens
        started = perf_counter()
        results = await asyncio.gather(
            current.search.run(f"test-{index}", bot_name="fixture"),
            current.url.run(f"https://example.org/page/{index}", bot_name="fixture"),
            current.translator.translate(f"t{index}"),
            current.images._race([f"https://example.org/image/{index}"]),
            current.reverse.run(image_bytes=png, image_hash=f"sample-{index}"),
        )
        durations.append((perf_counter() - started) * 1000)
        assert f"test-{index}" in results[0] and results[1] == "summary"
        assert results[2].translations == ["ok"] and results[3][2] == "image/png"
        assert "example.org/match" in results[4]

    reloads = []
    with (
        patch.object(content_fetcher, "fetch_public_resource", local),
        patch.object(image_search_pipeline, "fetch_public_resource", local),
    ):
        for i in range(3):
            await group(-1 - i)
        measurements["warm"] = snapshot()
        durations.clear()
        for epoch in range(10):
            for slot in range(4):
                await group(epoch * 4 + slot)
            raw["models"]["temperature"] = 0.2 if epoch % 2 else 0.4
            plugin.set_plugin_config(raw)
            start = perf_counter()
            await plugin.on_config_update("self", raw, str(epoch))
            reloads.append((perf_counter() - start) * 1000)
            await plugin._retired.join()
            assert plugin._runtime.reverse.google_lens is lens
        measurements["after"] = snapshot()
    return {
        "operations": len(durations) * 5,
        "warmup_operations": 15,
        "group_ms": stats(durations),
        "reload_ms": stats(reloads),
    }
