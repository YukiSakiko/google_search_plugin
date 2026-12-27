"""真实 HTTP/CONNECT 代理测试。两个本地域名的已验证地址相同，代理不会对外拨号。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
import asyncio
import contextlib
import ssl
import tempfile
import unittest

import aiohttp

from plugins.google_search_plugin.pipelines import public_fetch as public

try:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
except ImportError:
    x509 = None

_HOSTS = ("alpha.example.org", "beta.example.org")
_PINNED_IP = "1.1.1.1"


def tls_contexts() -> tuple[ssl.SSLContext, ssl.SSLContext]:
    # 每轮即时生成，仅信任本测试的两个域名，不依赖系统根证书或关闭 TLS 校验。
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, _HOSTS[0])])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=5))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(host) for host in _HOSTS]), critical=False)
        .sign(key, hashes.SHA256())
        .public_bytes(serialization.Encoding.PEM)
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    with tempfile.TemporaryDirectory(prefix="gsp-tls-") as directory:
        chain = Path(directory, "chain.pem")
        chain.write_bytes(
            certificate
            + key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
        )
        server.load_cert_chain(str(chain))
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.load_verify_locations(cadata=certificate.decode("ascii"))
    return server, client


async def read_request(reader: asyncio.StreamReader) -> tuple[str, str, str]:
    block = (await reader.readuntil(b"\r\n\r\n")).decode("ascii").split("\r\n")
    method, target, _ = block[0].split()
    host = next(line.split(":", 1)[1].strip() for line in block[1:] if line.lower().startswith("host:"))
    return method, target, host


class ProxyFetchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.received = []
        self.server_tls = None
        self.sni = {}
        server = await asyncio.start_server(self.proxy_connection, "127.0.0.1", 0)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        self.proxy = "http://127.0.0.1:" + str(server.sockets[0].getsockname()[1])
        self.pool = public.PublicFetchPool(self.proxy)
        self.addAsyncCleanup(self.pool.aclose)
        self.resolve = self.enterContext(patch.object(public, "_public_addresses", return_value=[_PINNED_IP]))

    async def proxy_connection(self, reader, writer):
        try:
            method, destination, host = await read_request(reader)
            sni = None
            if method == "CONNECT":
                writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await writer.drain()
                await writer.start_tls(self.server_tls, ssl_handshake_timeout=3)
                sni = self.sni[writer.get_extra_info("ssl_object")]
                _, path, host = await read_request(reader)
            else:
                path = destination
            # 保持隧道可复用，否则即使客户端误把不同域名混入同一连接也无法复现。
            while True:
                self.received.append((destination, host, sni))
                if path == "/redirect":
                    response = (
                        "HTTP/1.1 302 Found\r\nLocation: https://beta.example.org:8443/destination\r\n"
                        "Content-Length: 0\r\n\r\n"
                    )
                elif path.endswith("/private"):
                    response = "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1/\r\nContent-Length: 0\r\n\r\n"
                else:
                    response = (
                        f"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {len(host)}\r\n\r\n{host}"
                    )
                writer.write(response.encode())
                await writer.drain()
                try:
                    _, path, host = await read_request(reader)
                except (asyncio.IncompleteReadError, ConnectionError):
                    break
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def download(self, url):
        return await public.fetch_public_resource(
            url, proxy=self.proxy, timeout=4, max_bytes=1024, pool=self.pool, allowed_types=public.HTML_TYPES
        )

    async def test_http_absolute_form_uses_numeric_ip_with_original_host(self):
        urls = [f"http://{host}:8080/report" for host in _HOSTS]
        pages = await asyncio.gather(*(self.download(url) for url in urls))
        self.assertEqual([page.body.decode() for page in pages], [f"{host}:8080" for host in _HOSTS])
        self.assertCountEqual(
            self.received, [(f"http://{_PINNED_IP}:8080/report", f"{host}:8080", None) for host in _HOSTS]
        )

    async def test_private_redirect_does_not_trigger_second_proxy_request(self):
        with self.assertRaisesRegex(public.PublicFetchError, "不是公网"):
            await self.download("http://alpha.example.org/private")
        self.assertEqual(self.received, [(f"http://{_PINNED_IP}/private", _HOSTS[0], None)])
        self.assertEqual(self.resolve.await_count, 1)

    async def test_only_explicitly_trusted_proxy_can_resolve_hostnames(self):
        self.resolve.side_effect = public.PublicFetchError("目标不是公网地址")
        url = "http://alpha.example.org/report"
        with self.assertRaisesRegex(public.PublicFetchError, "不是公网"):
            await self.download(url)
        self.assertFalse(self.received)
        self.pool = public.PublicFetchPool(self.proxy, strict_proxy_pinning=False)
        self.addAsyncCleanup(self.pool.aclose)
        self.assertEqual((await self.download(url)).body, b"alpha.example.org")
        for host in ("0x7f000001", "127.0.0.1", "0x7f.0.0.1", "198.18.0.1", "[::1]", "user@example.org"):
            with self.subTest(host=host), self.assertRaises(public.PublicFetchError):
                await self.download(f"http://{host}/")
        with self.assertRaisesRegex(public.PublicFetchError, "不是公网"):
            await self.download("http://alpha.example.org/private")
        self.assertEqual(self.resolve.await_count, 1)
        self.assertEqual(self.received, [(url, _HOSTS[0], None), ("http://alpha.example.org/private", _HOSTS[0], None)])

    async def test_pinning_preserves_signed_query_and_canonicalizes_international_domain(self):
        await self.download("http://例子.测试/中文?sig=a%2fb%3F%26%23")
        self.assertEqual(
            self.received,
            [(f"http://{_PINNED_IP}/%E4%B8%AD%E6%96%87?sig=a%2fb%3F%26%23", "xn--fsqu00a.xn--0zwm56d", None)],
        )

    @unittest.skipIf(x509 is None, "TLS 测试的临时证书需安装 cryptography")
    async def test_connect_same_ip_separates_host_sni_and_cross_domain_redirect(self):
        self.server_tls, client_tls = await asyncio.to_thread(tls_contexts)

        def remember_sni(ssl_object, name, context):
            self.sni[ssl_object] = name

        self.server_tls.set_servername_callback(remember_sni)
        connector = aiohttp.TCPConnector
        with patch.object(public.aiohttp, "TCPConnector", side_effect=lambda **kw: connector(ssl=client_tls, **kw)):
            pages = await asyncio.gather(*(self.download(f"https://{host}:8443/page") for host in _HOSTS * 3))
            redirected = await self.download("https://alpha.example.org:8443/redirect")
        self.assertEqual([page.body.decode() for page in pages], [f"{host}:8443" for host in _HOSTS * 3])
        self.assertEqual(redirected.body.decode(), "beta.example.org:8443")
        self.assertEqual(self.resolve.await_count, 8)
        self.assertCountEqual(self.received, [(f"{_PINNED_IP}:8443", f"{host}:8443", host) for host in _HOSTS * 4])
