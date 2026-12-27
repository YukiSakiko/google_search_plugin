"""用独立插件实例验证直返搜索。从标准输入接收单行密钥 JSON，或用 --config 只读指定配置。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import argparse
import asyncio
import json
import logging
import sys
import time
import tomllib

if __package__:
    from ._bootstrap import bootstrap_plugin
    from .http_timing import connection_trace
else:
    from _bootstrap import bootstrap_plugin
    from http_timing import connection_trace

bootstrap_plugin()

from plugins.google_search_plugin.pipelines.engine_chain import SearchResponse
from plugins.google_search_plugin.pipelines.url_pipeline import is_url
from plugins.google_search_plugin.plugin import create_plugin

_PROVIDERS = ("anysearch", "exa", "keenable", "webz")


async def probe(provider: str, key: str | list[str], args: argparse.Namespace) -> dict:
    if provider not in _PROVIDERS or not args.query.strip() or is_url(args.query.strip()):
        raise ValueError("请选择直返引擎并输入搜索词")
    plugin = create_plugin()
    plugin._set_context(
        SimpleNamespace(
            logger=logging.getLogger(__name__),
            config=SimpleNamespace(get=AsyncMock(return_value="Probe")),
            component=SimpleNamespace(
                enable_component=AsyncMock(return_value={"success": True}),
                disable_component=AsyncMock(return_value={"success": True}),
            ),
        )
    )
    config = plugin.build_default_config()
    config["reverse_image"]["enabled"] = False
    config["engines"].update(
        {
            "exa_search_type": args.search_type,
            **json.loads(args.engine_options),
            f"{provider}_enabled": True,
            f"{provider}_api_keys": [key] if isinstance(key, str) and key else key or [],
        }
    )
    config["search_backend"].update(
        engine_order=[provider],
        timeout=args.timeout,
        max_results=args.num_results,
        fetch_content=True,
        proxy=getattr(args, "proxy", ""),
    )
    plugin.set_plugin_config(config)

    requests = []
    connections = []
    trace = connection_trace(connections)

    async def on_request_end(_session, _context, params):
        requests.append({"status": params.response.status})

    async def on_request_exception(_session, _context, params):
        requests.append({"error": type(params.exception).__name__})

    trace.on_request_end.append(on_request_end)
    trace.on_request_exception.append(on_request_exception)
    searches: list[SearchResponse] = []

    async def observed_search(*positional, **keywords):
        response = await original_search(*positional, **keywords)
        searches.append(response)
        return response

    cache_hit = cache_ms = None
    pool_verified = False if getattr(args, "check_pool", False) else None
    try:
        await plugin.on_load()
        runtime = plugin._runtime
        if runtime is None:
            raise RuntimeError("插件运行时没有加载")
        runtime.transport.add_trace(trace)
        original_search = runtime.chain.search_with_fallback
        with (
            patch.object(runtime.chain, "search_with_fallback", observed_search),
            patch.object(runtime.fetcher, "fetch_batch", side_effect=AssertionError("unexpected crawl")) as crawl,
            patch.object(
                runtime.search._llm, "generate", side_effect=AssertionError("unexpected local summary")
            ) as llm,
        ):
            start = time.perf_counter()
            result = await plugin.handle_web_search(question=args.query)
            elapsed = time.perf_counter() - start
            answer = result.get("content", "")
            found = searches[0].results if searches and searches[0].engine == provider else []
            if getattr(args, "check_cache", False) and found:
                before = len(requests)
                start = time.perf_counter()
                repeated = await plugin.handle_web_search(question=args.query)
                cache_ms = round((time.perf_counter() - start) * 1000, 3)
                cache_hit = result == repeated and len(requests) == before and len(searches) == 1
            if pool_verified is False and found:
                runtime.search.clear_cache()
                before = len(connections)
                warm = await plugin.handle_web_search(question=args.query)
                pool_verified = bool(
                    warm.get("success") and len(connections) > before
                    and connections[-1]["reuse"] and 200 <= connections[-1]["status"] < 300
                )
    finally:
        await plugin.on_unload()

    bodies = [(r.content or r.abstract or r.snippet).strip() for r in found]
    limit = plugin.config.search_backend.max_content_length if provider in ("anysearch", "exa") else 0
    snippets_match = all((body[:limit] if limit else body) in answer for body in bodies)
    links_match = all(r.url in answer and r.published_at in answer for r in found)
    success = (
        result.get("name") == "web_search"
        and result.get("success") is True
        and 0 < len(found) <= args.num_results
        and any(200 <= request.get("status", 0) < 300 for request in requests)
        and snippets_match
        and links_match
        and not crawl.await_count
        and not llm.await_count
        and cache_hit is not False
        and pool_verified is not False
    )
    # 不输出网页标题、签名链接、搜索词或异常原文。
    return {
        "provider": provider,
        "search_type": args.search_type if provider == "exa" else None,
        "success": success,
        "requests": requests,
        "connections": connections,
        "pool_verified": pool_verified,
        "elapsed_seconds": round(elapsed, 3),
        "result_count": len(found),
        "dated_results": sum(bool(r.published_at) for r in found),
        "content_characters": sum(map(len, bodies)),
        "answer_characters": len(answer),
        "snippets_match": bool(found) and snippets_match,
        "links_and_dates_match": bool(found) and links_match,
        "local_crawl_calls": crawl.await_count,
        "local_llm_calls": llm.await_count,
        "cache_hit": cache_hit,
        "cache_ms": cache_ms,
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=(*_PROVIDERS, "both"), default="both", help="both 表示 AnySearch 和 Exa")
    parser.add_argument("--query", default="Python asyncio documentation")
    parser.add_argument("--num-results", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--search-type", choices=("auto", "lite", "deep-lite", "deep"), default="auto")
    parser.add_argument("--engine-options", default="{}", help="仅传非敏感的引擎选项 JSON")
    parser.add_argument("--config", type=Path, help="从指定 TOML 读取所选引擎的密钥和代理")
    parser.add_argument("--check-cache", action="store_true", help="首次命中后重复同一请求并检验缓存")
    parser.add_argument("--check-pool", action="store_true", help="清除结果缓存并额外请求一次，验证连接复用，可能消耗额度")
    args = parser.parse_args()
    providers = ("anysearch", "exa") if args.provider == "both" else (args.provider,)
    try:
        if args.config:
            with args.config.open("rb") as source:
                config = tomllib.load(source)
            credentials = {p: config["engines"].get(f"{p}_api_keys", []) for p in providers}
            args.proxy = config.get("search_backend", {}).get("proxy", "")
        else:
            credentials = json.loads(sys.stdin.readline() or "{}")
            args.proxy = credentials.get("proxy", "")
    except (AttributeError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"success": False, "error_type": type(exc).__name__}))
        return 1
    reports = []
    for provider in providers:
        try:
            reports.append(await probe(provider, credentials.get(provider, ""), args))
        except Exception as exc:  # noqa: BLE001
            reports.append({"provider": provider, "success": False, "error_type": type(exc).__name__})
    print(json.dumps(reports, ensure_ascii=False))
    return 0 if all(report["success"] for report in reports) else 1


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    raise SystemExit(asyncio.run(main()))
