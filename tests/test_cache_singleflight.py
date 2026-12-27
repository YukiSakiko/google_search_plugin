import asyncio
import unittest
import weakref
from unittest.mock import AsyncMock, patch

from plugins.google_search_plugin.core.cache import AsyncTTLCache


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_duplicate_waiter_releases_unused_payload_while_leader_runs(self):
        cache = AsyncTTLCache()
        gate = asyncio.Event()
        task = asyncio.create_task(cache.get_or_create("same", gate.wait))
        await asyncio.sleep(0)

        class Payload:
            async def load(self):
                raise AssertionError("duplicate loader ran")

        payload = Payload()
        ref = weakref.ref(payload)
        follower = asyncio.create_task(cache.get_or_create("same", payload.load))
        del payload
        await asyncio.sleep(0)
        try:
            self.assertIsNone(ref())
        finally:
            gate.set()
            await asyncio.gather(task, follower)
            await cache.aclose()

    def test_expiry_order_is_independent_of_lru_and_index_is_bounded(self):
        cache = AsyncTTLCache(maxsize=3, ttl=50)
        with patch("plugins.google_search_plugin.core.cache.time") as clock:
            clock.monotonic.return_value = 1
            cache.put("live", "1")
            cache.put("short", "2", ttl=3)
            cache.put("refresh", "3", ttl=2)
            cache.put("refresh", "4", ttl=9)
            self.assertEqual(cache.get("short"), "2")
            clock.monotonic.return_value = 5
            self.assertEqual(len(cache), 2)
            self.assertEqual(cache.get("refresh"), "4")
            self.assertEqual(cache.get("live"), "1")
            for i in range(300):
                cache.put(i, str(i), ttl=i + 1)
            self.assertEqual(sum(map(len, cache._expiry.values())), 3)
            self.assertLessEqual(len(cache._expiry), 3)
            cache.clear()
            self.assertFalse(cache._expiry)
            cache.put("valid", "yes")
            self.assertEqual(cache.get("valid"), "yes")

    async def test_coalesces_success_and_propagates_failure_then_retries(self):
        cache = AsyncTTLCache()
        load = AsyncMock(side_effect=[OSError("temporary"), "ok"])
        failed = await asyncio.gather(*(cache.get_or_create("q", load) for _ in range(10)), return_exceptions=True)
        self.assertTrue(all(isinstance(e, OSError) for e in failed))
        self.assertEqual(load.await_count, 1)
        self.assertFalse(cache._inflight)
        values = await asyncio.gather(*(cache.get_or_create("q", load) for _ in range(10)))
        self.assertEqual(values, ["ok"] * 10)
        self.assertEqual(await cache.get_or_create("q", load), "ok")
        self.assertEqual(load.await_count, 2)

    async def test_cancelling_one_waiter_preserves_the_other(self):
        cache = AsyncTTLCache()
        gate = asyncio.Event()
        load = AsyncMock(side_effect=gate.wait)
        first = asyncio.create_task(cache.get_or_create("q", load))
        second = asyncio.create_task(cache.get_or_create("q", load))
        await asyncio.sleep(0)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        gate.set()
        self.assertTrue(await second)
        load.assert_awaited_once()

    async def test_last_cancellation_releases_slot_without_leaving_work(self):
        cache = AsyncTTLCache(max_inflight=1)
        entered, stopped = asyncio.Event(), asyncio.Event()

        async def blocked():
            entered.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        first = asyncio.create_task(cache.get_or_create("a", blocked))
        await entered.wait()
        load = AsyncMock(return_value="b")
        waiting = [asyncio.create_task(cache.get_or_create("b", load)) for _ in range(4)]
        await asyncio.sleep(0)
        load.assert_not_awaited()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertTrue(stopped.is_set())
        self.assertEqual(await asyncio.wait_for(asyncio.gather(*waiting), 2), ["b"] * 4)
        load.assert_awaited_once()

    async def test_close_releases_waiting_and_active_tasks(self):
        cache = AsyncTTLCache(max_inflight=1)
        load = asyncio.Event().wait
        active = asyncio.create_task(cache.get_or_create("a", load))
        queued = asyncio.create_task(cache.get_or_create("b", load))
        await asyncio.sleep(0)
        await cache.aclose()
        with self.assertRaises(asyncio.CancelledError):
            await active
        with self.assertRaises(RuntimeError):
            await queued
        self.assertFalse(cache._inflight)
        await cache.aclose()

    async def test_clear_during_request_prevents_stale_refill_without_cancelling_callers(self):
        cache = AsyncTTLCache()
        gate = asyncio.Event()

        async def slow():
            await gate.wait()
            return "old"

        pending = asyncio.create_task(cache.get_or_create("q", slow))
        await asyncio.sleep(0)
        cache.clear()
        self.assertEqual(await cache.get_or_create("q", AsyncMock(return_value="new")), "new")
        gate.set()
        self.assertEqual(await pending, "old")
        self.assertEqual(cache.get("q"), "new")

    async def test_cancelled_loader_returning_from_cleanup_cannot_overwrite_replacement(self):
        cache = AsyncTTLCache()
        started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def interrupted():
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cleaning.set()
                await release.wait()
                return "old"

        pending = asyncio.create_task(cache.get_or_create("q", interrupted))
        await started.wait()
        pending.cancel()
        await cleaning.wait()
        self.assertEqual(await cache.get_or_create("q", AsyncMock(return_value="new")), "new")
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.assertEqual(cache.get("q"), "new")

    async def test_negative_and_disabled_cache(self):
        cache = AsyncTTLCache()
        load = AsyncMock(return_value="")
        await cache.get_or_create("x", load)
        self.assertIsNone(cache.get("x"))
        await cache.get_or_create("x", load, cache_if=lambda v: True, ttl=lambda v: 3)
        self.assertEqual(cache.get("x"), "")
        cache.put("x", "not cached", ttl=0)
        self.assertIsNone(cache.get("x"))

    def test_monotonic_expiry_lru_and_weight_limit(self):
        cache = AsyncTTLCache(maxsize=2, max_weight=5, weigh=len)
        with patch("plugins.google_search_plugin.core.cache.time") as clock:
            clock.monotonic.return_value = 10
            cache.put("a", "1")
            cache.put("b", "22", ttl=1)
            clock.monotonic.return_value = 11
            cache.put("c", "333")
            self.assertEqual(cache.get("a"), "1")
            self.assertIsNone(cache.get("b"))
            cache.put("d", "4444")
            self.assertIsNone(cache.get("c"))
            self.assertEqual(cache.get("a"), "1")
            cache.put("huge", "123456")
            self.assertIsNone(cache.get("huge"))
            clock.monotonic.return_value = 72
            self.assertIsNone(cache.get("a"))
            self.assertIsNone(cache.get("d"))
            self.assertEqual(len(cache), 0)

    def test_size_and_weight_pressure_do_not_drop_a_neighbor_on_update(self):
        cache = AsyncTTLCache(maxsize=3, max_weight=6, weigh=len)
        for key in "abc":
            cache.put(key, "x")
        cache.put("b", "yy", ttl=2)
        self.assertEqual([cache.get(k) for k in "abc"], ["x", "yy", "x"])
        cache.put("d", "zzzzz")
        self.assertEqual([cache.get(k) for k in "abcd"], [None, None, "x", "zzzzz"])
        self.assertEqual(cache._weight, 6)
        self.assertEqual(sum(map(len, cache._expiry.values())), 2)
