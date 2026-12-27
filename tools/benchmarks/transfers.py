"""稳定的 HTTP 回环测试，分别统计 You 批次、反搜上传字节数及处理时间。"""

from io import BytesIO
from time import perf_counter
from unittest.mock import patch
import asyncio
import random
import tracemalloc

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from PIL import Image

from plugins.google_search_plugin.search_engines.reverse_image.base import ReverseImageMatch, ReverseImageOutput
from plugins.google_search_plugin.search_engines.you import YouContentsClient

from . import stats
from .latency import plugin_fixture


async def _measure(call, args):
    for _ in range(args.warmup):
        await call()
    times = []
    for _ in range(args.samples):
        start = perf_counter()
        await call()
        times.append((perf_counter() - start) * 1000)
    tracemalloc.start()
    try:
        await call()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {**stats(times), "peak_bytes": peak}


async def run(args):
    active = peak = calls = 0
    seen = []

    async def contents(request):
        nonlocal active, peak, calls
        batch = (await request.json())["urls"]
        calls += 1
        seen.append(len(batch))
        active += 1
        peak = max(active, peak)
        try:
            await asyncio.sleep(0.1)
            return web.json_response([{"url": url, "markdown": "test " + url} for url in batch])
        finally:
            active -= 1

    app = web.Application()
    app.router.add_post("/contents", contents)
    async with TestServer(app, host="127.0.0.1") as server:
        post = ClientSession.post

        def local(session, endpoint, **kwargs):
            assert endpoint == "https://ydc-index.io/v1/contents"
            return post(session, server.make_url("/contents"), **kwargs)

        urls = [f"https://example.org/{idx}" for idx in range(25)]
        with patch.object(ClientSession, "post", local):
            client = YouContentsClient({"api_keys": ["fixture"]})

            async def batches():
                documents = await client.fetch_contents(urls)
                assert documents == {url: "test " + url for url in urls}

            you = await _measure(batches, args)
        assert calls == (args.warmup + args.samples + 1) * 3
        assert sorted(seen[:3]) == [5, 10, 10]

    # 对真实管线只截取最后的发送边界，不向服务商上传压力样本。
    with Image.frombytes("RGB", (1600, 1600), random.Random(42).randbytes(1600 * 1600 * 3)) as img, BytesIO() as buf:
        img.save(buf, "PNG", compress_level=0)
        data = buf.getvalue()
    sizes = []

    async def upload(*, image_bytes, image_url):
        sizes.append(len(image_bytes))
        return ReverseImageOutput(engine="yandex", matches=[ReverseImageMatch("Test", "https://example.org/card")])

    async with plugin_fixture(None) as plugin:
        pipe = plugin._reverse_image_pipeline if args.legacy else plugin._runtime.reverse
        pipe.search_raw = upload

        async def prepare():
            if args.legacy:
                pipe._cache.clear()
            else:
                pipe.clear_cache()
            assert "example.org/card" in await pipe.run(image_bytes=data)

        image = await _measure(prepare, args)
    assert len(sizes) == args.warmup + args.samples + 1 and len(set(sizes)) == 1
    return {
        "you": you,
        "batches": seen[:3],
        "inflight": peak,
        "image_preparation": image,
        "original_bytes": len(data),
        "upload_bytes": max(sizes),
    }
