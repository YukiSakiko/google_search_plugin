"""Tier A · 实际批量抓取和 15 MiB 反搜输入的事件循环延迟。"""

from contextlib import asynccontextmanager
from io import BytesIO
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit
import asyncio
import base64
import logging
import os
import tracemalloc

from aiohttp import ClientSession
from PIL import Image

from plugins.google_search_plugin.config import EnginesSection, SearchBackendSection
from plugins.google_search_plugin.pipelines import content_fetcher as fetch
from plugins.google_search_plugin.pipelines import public_fetch
from plugins.google_search_plugin.plugin import GoogleSearchPlugin
from plugins.google_search_plugin.search_engines.base import SearchResult
from plugins.google_search_plugin.search_engines.reverse_image.base import ReverseImageMatch, ReverseImageOutput

from . import stats
from .batch_server import PAGE, batch_server


async def timed(operation, args):
    for _ in range(args.warmup):
        await operation()
    durations, delays = [], []

    async def heartbeat():
        while True:
            t = perf_counter()
            await asyncio.sleep(0.001)
            delays.append(max(0, (perf_counter() - t) * 1000 - 1))

    probe = asyncio.create_task(heartbeat())
    try:
        await asyncio.sleep(0.25)
        idle = stats(delays)
        delays.clear()
        for _ in range(args.samples):
            start = perf_counter()
            await operation()
            durations.append((perf_counter() - start) * 1000)
            # 包括没有内部 await 的缓存命中也要让心跳完成调度。
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
    finally:
        probe.cancel()
        await asyncio.gather(probe, return_exceptions=True)
    tracemalloc.start()
    try:
        await operation()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {
        "wall": stats(durations),
        "heartbeat_extra": stats(delays),
        "idle_extra": idle,
        "peak_bytes": peak,
        "over_5ms": sum(t >= 5 for t in delays),
        "over_2ms": sum(t >= 2 for t in delays),
    }


async def batch(args):
    isolated = args.suite == "batch-server"
    async with (
        batch_server(isolated=isolated) as server,
        ClientSession(trust_env=False, auto_decompress=False) as client,
    ):
        # 受控的回环适配器只请求此测试服务器。插件生产代码仍拒绝访问本机。
        async def local(url, **kwargs):
            async with client.get(server.make_url(urlsplit(url).path), allow_redirects=False) as response:
                assert response.content_type in kwargs["allowed_types"]
                data = await public_fetch._read_body(response, kwargs["max_bytes"], False)
                return public_fetch.PublicResource(data, response.content_type, response.charset)

        workers = None
        if not args.legacy:
            from plugins.google_search_plugin.core.workers import WorkerPool

            workers = WorkerPool()
        site = SimpleNamespace(can_handle=lambda url: False, aclose=_noop)
        fetcher = fetch.ContentFetcher(
            backend_cfg=SearchBackendSection(),
            engines_cfg=EnginesSection(you_contents_enabled=False),
            you_contents=None,
            zhihu_extractor=site,
            **({"workers": workers} if workers else {}),
        )
        serial = 0
        counts = []

        async def once():
            nonlocal serial
            serial += 1
            rows = [SearchResult("body", str(server.make_url(f"/{serial}/{i}")), "") for i in range(15)]
            result = await fetcher.fetch_batch(rows, last_success_engine="bing")
            n = sum("body" in (r.content or r.abstract) for r in result)
            assert n == 15 if args.legacy else 4 <= n <= 5, n
            counts.append(n)

        try:
            with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}), patch.object(fetch, "fetch_public_resource", local):
                metric = await timed(once, args)
        finally:
            if workers:
                await fetcher.aclose()
                workers.close()
    return {
        "batch": metric,
        "page_bytes": len(PAGE),
        "inputs": 15,
        "usable_min": min(counts),
        "usable_max": max(counts),
        "requests": server.requests,
        "batches": serial,
        "server": "separate_process" if isolated else "same_loop",
    }


async def _noop():
    pass


@asynccontextmanager
async def plugin_fixture(resolve):
    plugin = GoogleSearchPlugin()
    cfg = plugin.build_default_config()
    cfg["reverse_image"].update(
        enabled=True, google_lens_enabled=False, yandex_enabled=True, bing_enabled=False, fetch_content=False
    )
    plugin.set_plugin_config(cfg)
    ctx = SimpleNamespace(
        logger=logging.getLogger("benchmark"), maisaka=SimpleNamespace(context=SimpleNamespace(resolve_image=resolve))
    )
    plugin._set_context(ctx)
    try:
        await plugin.on_load()
        yield plugin
    finally:
        await plugin.on_unload()


async def media(args):
    size = 15 * 1024 * 1024
    with BytesIO() as buf, Image.new("RGB", (2560, 2047), "navy") as frame:
        frame.save(buf, format="BMP")
        assert len(buf.getvalue()) <= size
        encoded = base64.b64encode(buf.getvalue().ljust(size, b"\0")).decode("ascii")

    async def resolve(*_args, **_kwargs):
        return {"success": True, "image": {"binary_data_base64": encoded, "binary_hash": "fixture-15MiB"}}

    async with plugin_fixture(resolve) as plugin:
        pipe = plugin._reverse_image_pipeline if args.legacy else plugin._runtime.reverse
        calls = 0

        async def local_search(**_):
            nonlocal calls
            calls += 1
            return ReverseImageOutput(engine="yandex", matches=[ReverseImageMatch("Test", "https://example.org/image")])

        pipe.search_raw = local_search

        async def hit():
            result = await plugin.handle_reverse_image_search(msg_id="1", stream_id="fixture")
            assert result["success"] and "example.org" in result["content"], result

        async def miss():
            if args.legacy:
                pipe._cache.clear()
            else:
                pipe.clear_cache()
            await hit()

        await hit()
        hits = await timed(hit, args)
        assert calls == 1
        misses = await timed(miss, args)
        assert calls == 2 + args.samples + args.warmup
        return {
            "cached": hits,
            "uncached": misses,
            "original_bytes": size,
            "base64_chars": len(encoded),
            "upstream_calls": calls,
        }
