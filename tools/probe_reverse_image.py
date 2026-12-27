"""Measure actual reverse-image tool calls with a public image and an isolated browser profile."""

from pathlib import Path
from types import SimpleNamespace
import argparse
import asyncio
import base64
import hashlib
import json
import logging
import tempfile
import time
import tomllib

if __package__:
    from ._bootstrap import bootstrap_plugin
    from .http_timing import connection_trace
else:
    from _bootstrap import bootstrap_plugin
    from http_timing import connection_trace

bootstrap_plugin()

from plugins.google_search_plugin.config import GoogleSearchPluginConfig
from plugins.google_search_plugin.pipelines.public_fetch import MAX_IMAGE_BYTES
from plugins.google_search_plugin.pipelines.reverse_image_pipeline import ReverseSearchOutcome
from plugins.google_search_plugin.plugin import GoogleSearchPlugin

PUBLIC_IMAGE = "https://www.python.org/static/community_logos/python-logo.png"


async def measure(args: argparse.Namespace, profile: str) -> bool:
    cfg = GoogleSearchPluginConfig()
    if args.public_file and not 0 < args.public_file.stat().st_size <= MAX_IMAGE_BYTES:
        raise ValueError("图片为空或超过 15 MiB")
    data = args.public_file.read_bytes() if args.public_file else None
    if args.config:
        # Reuse only transport settings, never the bot's cookies or browser directory.
        with args.config.open("rb") as source:
            transport = tomllib.load(source).get("search_backend", {})
        for field in ("timeout", "content_timeout", "proxy"):
            if field in transport:
                setattr(cfg.search_backend, field, transport[field])
    cfg.reverse_image.google_lens_profile_dir = profile
    cfg.reverse_image.google_lens_enabled = not args.no_lens
    if args.engine:
        for name in ("google_lens", "yandex", "bing"):
            setattr(cfg.reverse_image, f"{name}_enabled", name == args.engine)
    plugin = GoogleSearchPlugin()
    plugin.set_plugin_config(cfg.model_dump())
    # 模拟已解析的宿主图片。文件读取、摘要和编码不计入每次 Tool 的处理时间。
    image = {
        "binary_hash": hashlib.sha256(data).hexdigest(),
        "binary_data_base64": base64.b64encode(data).decode("ascii"),
    } if data is not None else None
    del data

    async def resolve_public_file(*_, **kwargs):
        return {"success": True, "image": image}

    plugin._set_context(SimpleNamespace(
        logger=logging.getLogger("probe"),
        maisaka=SimpleNamespace(context=SimpleNamespace(resolve_image=resolve_public_file)),
    ))
    try:
        await plugin.on_load()
        return await _measure_runs(plugin, args, image is not None)
    finally:
        await plugin.on_unload()


async def _trace_bing(engine, events: list[dict]) -> None:
    """curl_cffi 的连接时点是从请求开始累加的微秒数。仅输出阶段耗时和 HTTP 状态。"""
    from curl_cffi import CurlInfo

    client = await engine._get_client()
    client.curl_infos = [
        CurlInfo.NUM_CONNECTS, CurlInfo.NAMELOOKUP_TIME_T, CurlInfo.CONNECT_TIME_T, CurlInfo.APPCONNECT_TIME_T,
    ]
    request = client.request

    async def traced(*pos, **kw):
        response = await request(*pos, **kw)
        info = response.infos
        dns = info[CurlInfo.NAMELOOKUP_TIME_T]
        tcp = info[CurlInfo.CONNECT_TIME_T]
        tls = info[CurlInfo.APPCONNECT_TIME_T]
        events.append({
            "status": response.status_code, "reuse": info[CurlInfo.NUM_CONNECTS] == 0,
            "dns_ms": dns / 1000, "tcp_ms": max(tcp - dns, 0) / 1000,
            "tls_ms": max(tls - tcp, 0) / 1000, "connection_ms": max(tcp, tls) / 1000,
        })
        return response

    client.request = traced


async def _measure_runs(plugin: GoogleSearchPlugin, args: argparse.Namespace, file_input: bool) -> bool:
    runtime = plugin._runtime
    if runtime is None:
        raise RuntimeError("插件运行时没有加载")
    traces = {"download": [], "provider": [], "bing": []}
    runtime.fetch_pool.add_trace(connection_trace(traces["download"]))
    runtime.transport.add_trace(connection_trace(traces["provider"]))
    pipe = runtime.reverse
    lens = await pipe.get_lens() if runtime.config.reverse_image.google_lens_enabled else None
    stages = {}
    outcomes: list[ReverseSearchOutcome] = []
    read_cache = pipe.cached_outcome
    bounded = pipe._bounded_result
    search = pipe._search_engine
    bing_ready = False

    def cached(key):
        outcome = read_cache(key)
        if outcome:
            outcomes.append(outcome)
        return outcome

    async def observed_result(request):
        outcome = await bounded(request)
        outcomes.append(outcome)
        return outcome

    async def timed_engine(name, image_bytes, image_url):
        nonlocal bing_ready
        start = time.perf_counter()
        try:
            if name == "bing" and not bing_ready:
                await _trace_bing(pipe.bing, traces["bing"])
                bing_ready = True
            return await search(name, image_bytes, image_url)
        finally:
            stages[name] = round(time.perf_counter() - start, 3)

    pipe.cached_outcome = cached
    pipe._bounded_result = observed_result
    pipe._search_engine = timed_engine

    def observe(obj, name, label):
        original = getattr(obj, name)

        async def timed(*pos, **kw):
            start = time.perf_counter()
            try:
                return await original(*pos, **kw)
            finally:
                stages[label] = round(time.perf_counter() - start, 3)

        setattr(obj, name, timed)

    observe(pipe, "download_image_url", "download")
    if lens is not None:
        observe(lens, "_ensure_context", "browser_ready")
    ok = True
    for label in ["cold"] + ["warm"] * args.warm_runs + ["repeat"]:
        if label == "warm":
            pipe.clear_cache()
        stages.clear()
        outcomes.clear()
        for events in traces.values():
            events.clear()
        reused = lens is not None and lens._context is not None
        cooling = lens is not None and lens.cooldown_remaining_seconds() > 0
        start = time.perf_counter()
        if not file_input:
            result = await plugin.handle_reverse_image_search(image_url=args.url)
        else:
            result = await plugin.handle_reverse_image_search(msg_id="public-image", stream_id="probe")
        elapsed = time.perf_counter() - start
        body = result.get("content", "")
        matched = bool(result.get("success")) and "【以图搜图结果】" in body
        outcome = outcomes[-1] if matched and outcomes else None
        print(
            json.dumps(
                {
                    "run": label,
                    "seconds": round(elapsed, 3),
                    "stages": stages,
                    "connections": traces,
                    "matched": matched,
                    "engine": outcome.engine if outcome else None,
                    "source_count": body.count("](") if matched else 0,
                    "google_ai_overview": matched and "\n### Google AI 概览\n" in body,
                    "cache_hit": bool(outcome and outcome.from_cache),
                    "mentions_python": "python" in body.lower(),
                    "browser_already_open": reused,
                    "lens_in_cooldown": cooling,
                }
            ),
            flush=True,
        )
        ok = ok and matched
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional plugin TOML for proxy and timeouts only")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--url", default=PUBLIC_IMAGE, help="Public image that may be sent to search providers")
    source.add_argument("--public-file", type=Path, help="Public image file to upload, skipping URL download")
    parser.add_argument("--warm-runs", type=int, choices=range(6), default=2)
    providers = parser.add_mutually_exclusive_group()
    providers.add_argument("--no-lens", action="store_true", help="Skip Google Lens")
    providers.add_argument("--engine", choices=("google_lens", "yandex", "bing"), help="Test just one provider")
    options = parser.parse_args()
    logging.disable(logging.CRITICAL)
    with tempfile.TemporaryDirectory(prefix="maibot-lens-probe-", ignore_cleanup_errors=True) as tmp:
        raise SystemExit(0 if asyncio.run(measure(options, tmp)) else 1)
