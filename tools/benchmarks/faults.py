"""Tier B · 所有请求仅发往当前进程的本地服务器，输入不含真实凭据。"""

from collections import Counter
from io import BytesIO
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit
import asyncio
import gzip
import threading

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from plugins.google_search_plugin.core.http import HttpTransport, ResponseTooLarge, read_limited
from plugins.google_search_plugin.core.workers import WorkerPool
from plugins.google_search_plugin.pipelines import image_search_pipeline as images
from plugins.google_search_plugin.pipelines import public_fetch
from plugins.google_search_plugin.search_engines.duckduckgo import DuckDuckGoEngine
from plugins.google_search_plugin.search_engines.exa import ExaEngine
from plugins.google_search_plugin.search_engines.reverse_image.base import ReverseImageMatch, ReverseImageOutput

from . import stats
from .latency import plugin_fixture


def _png():
    with BytesIO() as buf, Image.new("RGB", (32, 32), "green") as img:
        img.save(buf, "PNG")
        return buf.getvalue()


async def _isolate_workers():
    pool = WorkerPool()
    ready = threading.Barrier(4, timeout=5)
    finished = threading.Event()

    def block(*args, **kwargs):
        ready.wait()
        finished.wait(10)
        return []

    engine = DuckDuckGoEngine({"_workers": pool, "timeout": 15})
    with patch("plugins.google_search_plugin.search_engines.duckduckgo._ddgs_search", block):
        await asyncio.to_thread(lambda: 1)
        jobs = [asyncio.create_task(engine.search(f"test{i}", 1)) for i in range(4)]
        try:
            await asyncio.sleep(0.25)
            assert all(not task.done() for task in jobs)
            values = []
            for _ in range(100):
                start = perf_counter()
                await asyncio.to_thread(lambda: 1)
                values.append((perf_counter() - start) * 1000)
            await asyncio.gather(*jobs)
            return stats(values)
        finally:
            finished.set()
            await asyncio.gather(*jobs, return_exceptions=True)
            pool.close()


async def run(args):
    if args.legacy:
        raise ValueError("Tier B 需要已实现缓存和传输层的版本")
    count = Counter()
    requests = []
    png = _png()
    release = asyncio.Event()

    async def serve(request):
        name = request.match_info["name"]
        count[name] += 1
        if name == "proxy":
            assert request.raw_path.startswith("http://fixture.invalid/")
        if name.startswith("hang"):
            try:
                await asyncio.wait_for(release.wait(), 30)
            except TimeoutError:
                pass
            return web.Response(status=504)
        if name == "fake":
            response = web.StreamResponse(headers={"Content-Type": "image/png"})
            await response.prepare(request)
            try:
                for _ in range(240):
                    await response.write(b"x" * 65536)
                    await asyncio.sleep(0.002)
            except ConnectionResetError:
                pass
            return response
        if name == "gzip":
            return web.Response(body=gzip.compress(b"z" * (3 * 1024 * 1024)), headers={"Content-Encoding": "gzip"})
        await asyncio.sleep(0.25 if name == "proxy" else 0.1)
        if name == "good":
            return web.Response(body=png, content_type="image/png")
        if name == "api":
            token = request.headers["x-api-key"]
            requests.append(token)
            query = (await request.json())["query"]
            status = int(query) if query.isdecimal() else 401 if token.startswith("dead") else 200
            return web.json_response(
                {"results": [{"url": "https://example.org/1", "title": "Mock", "text": "body"}]}, status=status
            )
        return web.Response(text="fixture text")

    app = web.Application()
    app.router.add_route("*", "/{name}", serve)
    async with TestServer(app, host="127.0.0.1") as server:
        transport = HttpTransport()
        client = transport.session()

        def url(name):
            return str(server.make_url("/" + name))

        async def read(name):
            proxy = url("") if name == "proxy" else None
            target = "http://fixture.invalid/proxy" if proxy else url(name)
            async with client.get(target, proxy=proxy, allow_redirects=False) as response:
                return await read_limited(response)

        results = {}
        try:
            keys = [f"dead-{i}" for i in range(4)] + ["valid"]

            def engine():
                obj = ExaEngine({"api_keys": keys, "timeout": 2, "_transport": transport})
                obj._iter_api_keys = lambda: keys.copy()
                return obj

            # 保留服务商的 URL 检查、状态分类和轮换逻辑，只将网络发往本地服务。
            original_post = client.post

            def post(_service, **kwargs):
                return original_post(url("api"), **kwargs)

            with patch.object(client, "post", post):
                exa = engine()
                start = perf_counter()
                assert await exa.search("rotation", 1)
                results["rotation_ms"] = (perf_counter() - start) * 1000
                assert requests == keys
                requests.clear()
                assert await exa.search("rotation again", 1)
                results["dead_key_retries"] = sum(k.startswith("dead") for k in requests)
                for code in (400, 503, 429):
                    requests.clear()
                    other = engine()
                    assert not await other.search(str(code), 1)
                    results[f"http_{code}_calls"] = len(requests)
                    if code == 429:
                        requests.clear()
                        assert not await other.search("again", 1)
                        results["cooling_key_calls"] = len(requests)
                from plugins.google_search_plugin.config import EnginesSection, SearchBackendSection
                from plugins.google_search_plugin.pipelines.engine_chain import EngineChain

                chain = EngineChain(
                    EnginesSection(exa_enabled=True, exa_api_keys=["valid"]),
                    SearchBackendSection(engine_order=["exa"], timeout=2),
                    transport=transport,
                )
                for _ in range(2):
                    await chain.search_with_fallback("503", 1)
                requests.clear()
                await chain.search_with_fallback("503", 1)
                results["open_circuit_calls"] = len(requests)
            try:
                await read("gzip")
            except ResponseTooLarge:
                results["gzip_blocked"] = True
            else:
                raise AssertionError("gzip expansion limit not enforced")
            results.update(await _exercise_plugin(read, client, url, count, png))
        finally:
            release.set()
            await transport.aclose()
    results["ddg_default_executor"] = await _isolate_workers()
    return results


async def _exercise_plugin(read, client, url, count, png):
    from plugins.google_search_plugin.pipelines.engine_chain import SearchResponse
    from plugins.google_search_plugin.search_engines.base import SearchResult

    results = {}
    async with plugin_fixture(None) as plugin:
        runtime = plugin._runtime
        reverse = runtime.reverse

        async def search(*args, **kwargs):
            body = (await read("query")).decode()
            return SearchResponse([SearchResult("Mock", "https://example.org", body, content=body)], "exa")

        async def source(*args, **kwargs):
            return (await read("proxy")).decode()

        async def summarize(prompt):
            return "summary"

        async def match(**kwargs):
            await read("image")
            return ReverseImageOutput(engine="yandex", matches=[ReverseImageMatch("Source", "https://example.org")])

        runtime.chain.search_with_fallback = search
        runtime.fetcher.fetch_single = source
        runtime.url._llm.generate = summarize
        reverse.search_raw = match
        for name, invoke in (
            ("query", lambda: runtime.search.run("test", bot_name="Bench")),
            ("proxy", lambda: runtime.url.run("https://example.org/test", bot_name="Bench")),
            ("image", lambda: reverse.run(image_bytes=png, image_hash="fixture")),
        ):
            start = perf_counter()
            responses = await asyncio.gather(*(invoke() for _ in range(10)))
            cold = (perf_counter() - start) * 1000
            assert len(set(responses)) == 1 and responses[0]
            start = perf_counter()
            assert await invoke() == responses[0]
            results[name] = {"upstream": count[name], "ten_ms": cold, "hit_ms": (perf_counter() - start) * 1000}

        fake_bytes = 0

        async def download(target, **kwargs):
            name = urlsplit(target).path[1:]
            async with client.get(url(name), allow_redirects=False) as response:

                async def chunks(n):
                    nonlocal fake_bytes
                    async for data in response.content.iter_chunked(n):
                        if name == "fake":
                            fake_bytes += len(data)
                        yield data

                limited = SimpleNamespace(
                    content_length=response.content_length,
                    headers=response.headers,
                    content=SimpleNamespace(iter_chunked=chunks),
                )
                raw = await public_fetch._read_body(limited, kwargs["max_bytes"], True)
                return public_fetch.PublicResource(raw, "image/png", None)

        with patch.object(images, "fetch_public_resource", download):
            start = perf_counter()
            candidates = [f"https://example.org/{n}" for n in ("hang1", "hang2", "hang3", "fake", "good")]
            chosen = await asyncio.wait_for(runtime.images._race(candidates), 15)
            results["images_ms"] = (perf_counter() - start) * 1000
            assert chosen and chosen[1].endswith("/good")
            results["fake_bytes"] = fake_bytes
            results["requests"] = dict(count)

        closed = 0

        async def lens_close():
            nonlocal closed
            closed += 1

        before = runtime.reverse.google_lens
        with patch.object(before, "aclose", lens_close):
            times = []
            for _ in range(100):
                start = perf_counter()
                await plugin.on_config_update("model", {}, "bench")
                times.append((perf_counter() - start) * 1000)
            results["reload"] = stats(times)
            results["lens_closed"] = closed
            assert plugin._runtime.reverse.google_lens is before

    return results
