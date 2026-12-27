"""公网网页和图片共用的有界下载。每一跳只能连接已验证的地址。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit
import asyncio
import ipaddress
import logging
import re
import socket
import sys

from yarl import URL
import aiohttp

from ..core.compression import InvalidEncoding, ResponseTooLarge, iter_decoded
from ..core.urls import is_http_url

logger = logging.getLogger(__name__)
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_HTML_BYTES = 2 * 1024 * 1024
HTML_TYPES = frozenset({"text/html", "application/xhtml+xml", "text/plain"})
IMAGE_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/pjpeg",
        "image/gif",
        "image/webp",
        "image/bmp",
        "image/x-ms-bmp",
        "image/avif",
        "application/octet-stream",
        "binary/octet-stream",
    }
)
_PUBLIC_V6 = ipaddress.IPv6Network("2000::/3")
_NUMERIC_HOST = re.compile(r"(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+))*\.?", re.IGNORECASE)
_HTTP_FIELD = re.compile(r"[\x20-\x7e]{1,1024}")
_INVALID_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")
_PATH_SAFE = "!$&'()*+,;=:@/%"
_DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class PublicFetchError(ValueError):
    """无法安全下载公网资源。"""


@dataclass(frozen=True, slots=True)
class PublicResource:
    body: bytes
    content_type: str
    charset: str | None
    etag: str = ""
    last_modified: str = ""
    not_modified: bool = False
    cache_control: str = ""


def _target_url(value: str) -> URL:
    # yarl 默认将 %2F、%3F 等改写为字面量，会破坏部分 CDN 的签名。主机名仍使用规范化结果。
    target = URL(value)
    if "%" not in value or _INVALID_ESCAPE.search(value):
        return target
    parts = urlsplit(value)
    return URL.build(
        scheme=target.scheme,
        authority=target.raw_authority,
        path=quote(parts.path, safe=_PATH_SAFE),
        query_string=quote(parts.query, safe=_PATH_SAFE + "?"),
        encoded=True,
    )


def _check_ip(value: str) -> str:
    addr = ipaddress.ip_address(value)
    if (
        not addr.is_global
        or addr.is_multicast
        or addr.is_reserved
        or (isinstance(addr, ipaddress.IPv6Address) and (addr not in _PUBLIC_V6 or addr.sixtofour or addr.teredo))
    ):
        raise PublicFetchError("目标不是公网地址")
    return str(addr)


def _check_target(url: URL) -> str:
    host = url.raw_host
    if not host or not is_http_url(str(url)) or "%" in host:
        raise PublicFetchError("只支持不含账户信息的公网图片或网页地址")
    if host.rstrip(".") == "localhost" or host.rstrip(".").endswith(".localhost"):
        raise PublicFetchError("目标不是公网地址")
    # TCPConnector 对字面 IP 不经过 resolver，非标准数字写法也不能交给系统二次解释。
    if ":" in host or host.replace(".", "").isdigit() or _NUMERIC_HOST.fullmatch(host):
        _check_ip(host)
    return host


async def _resolve_addresses(host: str) -> list[str]:
    if sys.platform == "win32":
        from ..core.windows_dns import resolve

        return await resolve(host)
    records = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [sockaddr[0] for _, _, _, _, sockaddr in records]


async def _public_addresses(url: URL) -> list[str]:
    records = await _resolve_addresses(_check_target(url))
    addresses = list(dict.fromkeys(_check_ip(ip) for ip in records))
    if not addresses:
        raise PublicFetchError("无法解析公网地址")
    return addresses


async def is_public_destination(url: str) -> bool:
    """筛选允许转交正文服务的地址，实际本地下载仍须逐跳重新校验并固定 IP。"""
    if not is_http_url(url):
        return False
    try:
        await _public_addresses(URL(url))
    except (OSError, ValueError):
        return False
    return True


class _PublicResolver(aiohttp.abc.AbstractResolver):
    """直连仅将本次校验过的地址交给连接器，保留双栈并发拨号和原始 TLS 主机名。"""

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_UNSPEC) -> list[dict[str, Any]]:
        addresses = await _public_addresses(URL.build(scheme="https", host=host, port=port))
        return [
            {
                "hostname": host,
                "host": ip,
                "port": port,
                "family": socket.AF_INET6 if ":" in ip else socket.AF_INET,
                "proto": socket.IPPROTO_TCP,
                "flags": socket.AI_NUMERICHOST | socket.AI_NUMERICSERV,
            }
            for ip in addresses
        ]

    async def close(self) -> None:
        pass


def _new_session(proxy: str | None, trace_configs: list[aiohttp.TraceConfig] | None = None) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        trust_env=False,
        cookie_jar=aiohttp.DummyCookieJar(),
        auto_decompress=False,
        trace_configs=trace_configs,
        connector=aiohttp.TCPConnector(
            # 代理隧道按 IP 建立，不能让不同的域名复用同一条 TLS 连接。
            force_close=bool(proxy),
            resolver=None if proxy else _PublicResolver(),
            use_dns_cache=False,
            happy_eyeballs_delay=0.25,
            limit=12,
            limit_per_host=6,
        ),
    )


class PublicFetchPool:
    """仅供不携带凭证的公网下载使用，与服务商 API 连接完全隔离。"""

    def __init__(
        self,
        proxy: str | None = None,
        *,
        strict_proxy_pinning: bool = True,
        trace_configs: list[aiohttp.TraceConfig] | None = None,
    ) -> None:
        self.proxy = proxy or None
        self.strict_proxy_pinning = strict_proxy_pinning is not False or not self.proxy
        self._trace_configs = list(trace_configs or ())
        self._session: aiohttp.ClientSession | None = None
        self._closed = False

    def add_trace(self, trace: aiohttp.TraceConfig) -> None:
        """独立诊断时在首次下载前挂载跟踪器。"""
        if self._closed or self._session is not None:
            raise RuntimeError("请在首次请求前注册 HTTP 跟踪器")
        self._trace_configs.append(trace)

    def session(self) -> aiohttp.ClientSession:
        if self._closed:
            raise RuntimeError("公网下载会话已关闭")
        if self._session is None:
            self._session = _new_session(self.proxy, self._trace_configs)
        return self._session

    async def aclose(self) -> None:
        self._closed = True
        if self._session is not None:
            await self._session.close()
            self._session = None


@asynccontextmanager
async def _session_scope(proxy: str | None, pool: PublicFetchPool | None):
    if pool is None:
        async with _new_session(proxy) as session:
            yield session
    else:
        if pool.proxy != (proxy or None):
            raise PublicFetchError("公网下载代理与连接池配置不一致")
        yield pool.session()


async def _read_body(response: aiohttp.ClientResponse, max_bytes: int, image_only: bool) -> bytes:
    if response.content_length is not None and response.content_length > max_bytes:
        raise PublicFetchError("下载内容过大")
    data: list[bytes] = []
    fragments: list[bytes] = []
    buffered = 0
    chunks = response.content.iter_chunked(65536)
    prefix = b""
    required = 12 if image_only else 0
    async for block in iter_decoded(chunks, response.headers.get("Content-Encoding"), max_bytes):
        if required:
            prefix += block[: 64 - len(prefix)]
            # AVIF 兼容品牌有时排在 ftyp 的主品牌之后，其他格式只需 12 字节。
            if prefix[4:12] in (b"ftypmif1", b"ftypmsf1"):
                required = min(64, int.from_bytes(prefix[:4], "big"))
            if len(prefix) >= required:
                _check_image(prefix)
                required = 0
        # 极碎的响应会使最终 join 的临时指针表远大于正文。只为这些短块做小批合并。
        if fragments or len(block) < 4096:
            fragments.append(block)
            buffered += len(block)
            if buffered >= 16384 or len(fragments) >= 2048:
                data.append(b"".join(fragments))
                fragments.clear()
                buffered = 0
        else:
            data.append(block)
    if required:
        _check_image(prefix)
    data.extend(fragments)
    return data[0] if len(data) == 1 else b"".join(data)


def _check_image(data: bytes) -> None:
    from ..core.image_media import detect_image_mime_and_ext

    if not detect_image_mime_and_ext(data)[0]:
        raise PublicFetchError("下载内容不是支持的图片")


def _validator(value: str) -> str:
    """只允许有界的可打印字段值原样用于下次请求。"""
    return value if isinstance(value, str) and _HTTP_FIELD.fullmatch(value) and value.strip() != "*" else ""


async def fetch_public_resource(
    url: str,
    *,
    proxy: str | None,
    timeout: float,
    max_bytes: int,
    user_agent: str = _DEFAULT_UA,
    allowed_types: frozenset[str] | None = None,
    image_only: bool = False,
    pool: PublicFetchPool | None = None,
    etag: str = "",
    last_modified: str = "",
) -> PublicResource:
    """限制每跳地址、重定向次数、总耗时及传输与解压后的大小。"""
    if not is_http_url(url) or max_bytes <= 0 or timeout <= 0:
        raise PublicFetchError("公网下载地址或限制无效")
    try:
        target = _target_url(url)
        limits = aiohttp.ClientTimeout(total=None, sock_connect=min(4, timeout), sock_read=timeout)
        async with asyncio.timeout(timeout), _session_scope(proxy, pool) as session:
            pin = proxy and (pool is None or pool.strict_proxy_pinning)
            for hop in range(6):
                host = _check_target(target)
                # 默认将已验证的公网 IP 交给代理。仅显式信任的代理可自行解析域名。
                destinations = [target.with_host(ip) for ip in await _public_addresses(target)] if pin else [target]
                headers = {
                    "Host": target.raw_authority,
                    "User-Agent": user_agent,
                    "Accept-Encoding": "gzip, deflate, br",
                }
                # 验证器只属于原始 URL，重定向后不可发送，也不缓存新目标的验证器。
                if not hop:
                    if tag := _validator(etag):
                        headers["If-None-Match"] = tag
                    if modified := _validator(last_modified):
                        headers["If-Modified-Since"] = modified
                for index, destination in enumerate(destinations):
                    try:
                        async with session.get(
                            destination,
                            headers=headers,
                            proxy=proxy or None,
                            server_hostname=host,
                            allow_redirects=False,
                            timeout=limits,
                        ) as response:
                            if response.status in {301, 302, 303, 307, 308}:
                                location = response.headers.get("Location")
                                if not location:
                                    raise PublicFetchError("重定向缺少目标地址")
                                if urlsplit(location).username is not None:
                                    raise PublicFetchError("重定向地址不能包含账户信息")
                                target = target.join(_target_url(location))
                                break
                            unchanged = response.status == 304 and (
                                "If-None-Match" in headers or "If-Modified-Since" in headers
                            )
                            if response.status != 200 and not unchanged:
                                raise PublicFetchError(f"下载失败（HTTP {response.status}）")
                            if not unchanged and (
                                (allowed_types is not None and response.content_type not in allowed_types)
                                or (image_only and response.content_type not in IMAGE_TYPES)
                            ):
                                raise PublicFetchError("不支持该响应的内容类型")
                            body = b"" if unchanged else await _read_body(response, max_bytes, image_only)
                            return PublicResource(
                                body,
                                response.content_type,
                                response.charset,
                                etag="" if hop else _validator(response.headers.get("ETag", "")),
                                last_modified="" if hop else _validator(response.headers.get("Last-Modified", "")),
                                not_modified=unchanged,
                                cache_control=response.headers.get("Cache-Control", ""),
                            )
                    except (aiohttp.ClientConnectorError, aiohttp.ServerTimeoutError):
                        if index == len(destinations) - 1:
                            raise
            raise PublicFetchError("重定向次数过多")
    except PublicFetchError:
        raise
    except (InvalidEncoding, ResponseTooLarge) as exc:
        raise PublicFetchError(str(exc)) from None
    except (aiohttp.ClientError, OSError, ValueError) as exc:
        logger.debug("公网下载失败，异常类型 %s", type(exc).__name__)
        raise PublicFetchError("无法连接到公网资源") from None
