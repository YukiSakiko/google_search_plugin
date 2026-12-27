from unittest.mock import patch
import asyncio
import threading
import unittest

from plugins.google_search_plugin.core.workers import WorkerPool, run_worker


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_holds_slot_until_actual_completion(self):
        pool = WorkerPool(1)
        self.addCleanup(pool.close)
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        finish = threading.Event()

        def block():
            loop.call_soon_threadsafe(started.set)
            finish.wait(2)
            raise ValueError("late error")

        with patch.object(pool._executor, "submit", wraps=pool._executor.submit) as submit:
            pending = asyncio.create_task(pool.run(block))
            try:
                await asyncio.wait_for(started.wait(), 1)
                pending.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await pending
                queued = asyncio.create_task(pool.run(pow, 2, 5))
                await asyncio.sleep(0)
                self.assertEqual(submit.call_count, 1)
                self.assertEqual(await asyncio.wait_for(asyncio.to_thread(int, 7), 1), 7)
            finally:
                finish.set()
            self.assertEqual(await asyncio.wait_for(queued, 1), 32)
            self.assertEqual(submit.call_count, 2)

    async def test_runtime_exit_rejects_new_work(self):
        pool = WorkerPool()
        try:
            name = await run_worker(lambda: threading.current_thread().name, workers=pool)
            self.assertTrue(name.startswith("gsp-worker"))
            with self.assertRaises(ValueError):
                await pool.run(int, "not-a-number")
        finally:
            pool.close()
        pool.close()
        with self.assertRaises(RuntimeError):
            await pool.run(int, 1)

    async def test_standalone_scope_closes_after_failure(self):
        with patch.object(WorkerPool, "close", autospec=True, side_effect=WorkerPool.close) as close:
            with self.assertRaises(ValueError):
                await run_worker(int, "not-a-number")
            close.assert_called_once()
