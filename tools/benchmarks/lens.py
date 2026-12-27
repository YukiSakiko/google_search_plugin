"""本地浏览器只访问内存提供的 HTML，覆盖完整的标签页申请、等待、回收与轮换。"""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import asyncio

from PIL import Image

from plugins.google_search_plugin.search_engines.reverse_image.google_lens import GoogleLensReverseEngine

from . import stats


def _png():
    with BytesIO() as buf, Image.new("RGB", (32, 32), "green") as frame:
        frame.save(buf, "PNG")
        return buf.getvalue()


async def run(args):
    with TemporaryDirectory(prefix="lens-timing-", ignore_cleanup_errors=True) as tmp:
        lens = GoogleLensReverseEngine(overview_wait_seconds=6, profile_dir=str(Path(tmp) / "profile"))
        prepared = []
        img = _png()

        async def page(route):
            await route.fulfill(body='<a href="https://example.org/match">Result only</a>', content_type="text/html")

        async def upload(context, data):
            if context not in prepared:
                prepared.append(context)
                await context.route("**/*", page)
            return "https://lens-bench.invalid/result", ""

        lens._upload_for_vsrid_url = upload

        async def search():
            result = await lens.search(image_bytes=img)
            assert not result.ai_overview and [r.url for r in result.matches] == ["https://example.org/match"], (
                result.error
            )

        try:
            start = perf_counter()
            await lens._ensure_context()
            cold = (perf_counter() - start) * 1000
            for _ in range(args.warmup):
                await search()
            times = []
            for _ in range(args.samples):
                start = perf_counter()
                await search()
                times.append((perf_counter() - start) * 1000)
            start = perf_counter()
            await asyncio.gather(*(search() for _ in range(3)))
            parallel = (perf_counter() - start) * 1000
        finally:
            await lens.aclose()
        return {
            "cold_start_ms": cold,
            "no_overview": stats(times),
            "three_calls_ms": parallel,
            "contexts": len(prepared),
            "pages_after_close": sum(len(ctx.pages) for ctx in prepared),
        }
