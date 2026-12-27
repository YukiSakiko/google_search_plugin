"""Measure actual reverse-image tool calls with a public image and an isolated browser profile."""

import argparse
import asyncio
import base64
import hashlib
import json
import logging
import tempfile
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from ._bootstrap import bootstrap_plugin
else:
    from _bootstrap import bootstrap_plugin

bootstrap_plugin()

from plugins.google_search_plugin.config import GoogleSearchPluginConfig
from plugins.google_search_plugin.pipelines.public_fetch import MAX_IMAGE_BYTES
from plugins.google_search_plugin.plugin import GoogleSearchPlugin

PUBLIC_IMAGE = "https://www.python.org/static/community_logos/python-logo.png"


async def measure(args, profile):
    cfg = GoogleSearchPluginConfig()
    if args.public_file and args.public_file.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("图片超过 15 MiB")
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
    # 模拟宿主返回的图片字段；两种输入都从真实 Tool 入口执行。
    async def resolve_public_file(*_, **kwargs):
        return {"success": True, "image": {
            "binary_hash": hashlib.sha256(data).hexdigest(),
            "binary_data_base64": base64.b64encode(data).decode("ascii"),
        }}

    plugin._set_context(SimpleNamespace(
        logger=logging.getLogger("probe"),
        maisaka=SimpleNamespace(context=SimpleNamespace(resolve_image=resolve_public_file)),
    ))
    try:
        await plugin.on_load()
        return await _measure_runs(plugin, args, data)
    finally:
        await plugin.on_unload()


async def _measure_runs(plugin, args, data):
    pipe = plugin._runtime.reverse
    stages = {}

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
    observe(pipe.google_lens, "_ensure_context", "browser_ready")
    for engine in ("google_lens", "yandex", "bing"):
        observe(getattr(pipe, engine), "search", engine)
    ok = True
    for label in ["cold"] + ["warm"] * args.warm_runs + ["repeat"]:
        if label == "warm":
            pipe.clear_cache()
        stages.clear()
        reused = pipe.google_lens._context is not None
        cooling = pipe.google_lens.cooldown_remaining_seconds() > 0
        start = time.perf_counter()
        if data is None:
            result = await plugin.handle_reverse_image_search(image_url=args.url)
        else:
            result = await plugin.handle_reverse_image_search(msg_id="public-image", stream_id="probe")
        elapsed = time.perf_counter() - start
        body = result.get("content", "")
        matched = bool(result.get("success")) and "【以图搜图结果】" in body
        ran_search = any(name in stages for name in ("google_lens", "yandex", "bing"))
        print(
            json.dumps(
                {
                    "run": label,
                    "seconds": round(elapsed, 3),
                    "stages": stages,
                    "matched": matched,
                    "engine": pipe.last_engine if matched else None,
                    "source_count": body.count("](") if matched else 0,
                    "google_ai_overview": matched and "\n### Google AI 概览\n" in body,
                    "cache_hit": matched and not ran_search,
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
