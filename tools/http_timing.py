"""只记录连接事件及时间，不保留请求地址、搜索词和凭据。"""

from time import perf_counter_ns

import aiohttp


def connection_trace(events: list[dict]) -> aiohttp.TraceConfig:
    trace = aiohttp.TraceConfig()

    async def start(_session, ctx, _params):
        ctx.created = False
        ctx.reused = False
        ctx.dns_ms = 0.0
        ctx.connect_ms = None

    async def create(_session, ctx, _params):
        ctx.created = True
        ctx.connect_start = perf_counter_ns()

    async def connected(_session, ctx, _params):
        ctx.connect_ms = (perf_counter_ns() - ctx.connect_start) / 1e6

    async def resolving(_session, ctx, _params):
        ctx.dns_start = perf_counter_ns()

    async def resolved(_session, ctx, _params):
        ctx.dns_ms += (perf_counter_ns() - ctx.dns_start) / 1e6

    async def reused(_session, ctx, _params):
        ctx.reused = True

    async def finish(_session, ctx, params):
        if ctx is None:
            return
        hit = ctx.reused and not ctx.created
        # aiohttp 的新连接事件包含 DNS、代理协商、TCP 和 TLS，不伪造细分耗时。
        events.append({
            "status": params.response.status,
            "reuse": hit,
            "dns_ms": round(ctx.dns_ms, 4),
            "connection_ms": 0 if hit else ctx.connect_ms,
            "tcp_ms": 0 if hit else None,
            "tls_ms": 0 if hit else None,
        })

    trace.on_request_start.append(start)
    trace.on_connection_create_start.append(create)
    trace.on_connection_create_end.append(connected)
    trace.on_dns_resolvehost_start.append(resolving)
    trace.on_dns_resolvehost_end.append(resolved)
    trace.on_connection_reuseconn.append(reused)
    trace.on_request_end.append(finish)
    return trace
