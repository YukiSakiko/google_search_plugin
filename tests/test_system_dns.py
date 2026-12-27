"""公网域名解析和取消的离线回归。"""

from types import SimpleNamespace
from unittest.mock import patch
import asyncio
import socket
import sys
import threading
import unittest

from plugins.google_search_plugin.pipelines import public_fetch


class SystemDNSTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolve_returns_ipv4_and_ipv6_addresses_without_contacting_a_remote_server(self):
        for host in ("127.0.0.1", "::1"):
            with self.subTest(host=host):
                self.assertEqual(await public_fetch._resolve_addresses(host), [host])

    async def test_non_windows_uses_loop_resolver(self):
        loop = asyncio.get_running_loop()
        rows = [
            (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("2606:4700:4700::1111", 0, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("1.1.1.1", 0)),
        ]
        with (
            patch.object(public_fetch, "sys", SimpleNamespace(platform="linux")),
            patch.object(loop, "getaddrinfo", return_value=rows) as dns,
        ):
            self.assertEqual(await public_fetch._resolve_addresses("example.org"), ["2606:4700:4700::1111", "1.1.1.1"])
        dns.assert_awaited_once_with("example.org", None, type=socket.SOCK_STREAM)


@unittest.skipUnless(sys.platform == "win32", "仅验证 Windows 系统解析器")
class WindowsDNSTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_waits_for_os_completion_before_releasing_handles(self):
        from plugins.google_search_plugin.core import windows_dns as dns

        loop = asyncio.get_running_loop()
        started, closed = asyncio.Event(), asyncio.Event()
        events = []

        def request(*args):
            loop.call_soon_threadsafe(started.set)
            return dns._IO_PENDING

        def wait(event, timeout):
            if timeout == 50:
                return dns._WAIT_TIMEOUT
            events.append("completed")
            return 0

        def close(event):
            events.append("closed")
            loop.call_soon_threadsafe(closed.set)

        with (
            patch.object(dns, "_create", return_value=1),
            patch.object(dns, "_query", request),
            patch.object(dns, "_wait", wait),
            patch.object(dns, "_status", side_effect=AssertionError("event already signalled")),
            patch.object(dns, "_cancel", side_effect=lambda _: events.append("cancelled")),
            patch.object(dns, "_close", close),
        ):
            task = asyncio.create_task(public_fetch._resolve_addresses("example.org"))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(closed.wait(), 2)
        self.assertEqual(events, ["cancelled", "completed", "closed"])

    def test_wait_failure_does_not_close_an_outstanding_lookup(self):
        from plugins.google_search_plugin.core import windows_dns as dns

        for failure in (None, OSError("cancel")):
            with (
                self.subTest(failure=failure),
                patch.object(dns, "_create", return_value=1),
                patch.object(dns, "_query", return_value=dns._IO_PENDING),
                patch.object(dns, "_wait", return_value=0xFFFFFFFF),
                patch.object(dns, "_cancel", return_value=6, side_effect=failure),
                patch.object(dns, "_status", side_effect=[dns._IN_PROGRESS, 0]) as state,
                patch.object(dns, "_close", side_effect=lambda _: self.assertEqual(state.call_count, 2)) as close,
                self.assertRaises(OSError),
            ):
                dns._lookup("example.org", threading.Event())
            close.assert_called_once_with(1)

    async def test_query_error_closes_event_and_does_not_retry_with_blocking_dns(self):
        from plugins.google_search_plugin.core import windows_dns as dns

        with (
            patch.object(dns, "_create", return_value=1),
            patch.object(dns, "_query", return_value=11001),
            patch.object(dns, "_close") as close,
            patch.object(socket, "getaddrinfo", side_effect=AssertionError("unexpected DNS retry")),
            self.assertRaises(socket.gaierror),
        ):
            await public_fetch._resolve_addresses("example.org")
        close.assert_called_once_with(1)

    def test_cancel_before_execution_does_not_allocate_any_handles(self):
        from plugins.google_search_plugin.core import windows_dns as dns

        stopped = threading.Event()
        stopped.set()
        with patch.object(dns, "_create", side_effect=AssertionError("unexpected event")):
            self.assertEqual(dns._lookup("example.org", stopped), [])
