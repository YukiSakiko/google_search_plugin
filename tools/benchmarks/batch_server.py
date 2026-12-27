"""网页基准的本机响应端，可隔离服务端发送响应所占用的事件循环时间。"""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
import asyncio

from aiohttp import web
from aiohttp.test_utils import TestServer
from yarl import URL

PAGE = b"<html><body><article>" + (b"<p>" + b"body " * 197 + b"</p>") * 155 + b"</article></body></html>"


@dataclass
class BatchOrigin:
    port: int = 0
    requests: int = 0

    def make_url(self, path: str) -> URL:
        return URL.build(scheme="http", host="127.0.0.1", port=self.port, path=path)

    async def serve(self, request: web.Request) -> web.Response:
        self.requests += 1
        return web.Response(body=PAGE, content_type="text/html", charset="utf-8")


@asynccontextmanager
async def _local_server():
    origin = BatchOrigin()
    app = web.Application()
    app.router.add_get("/{batch}/{rank}", origin.serve)
    async with TestServer(app, host="127.0.0.1") as server:
        origin.port = server.port
        yield origin


def _serve_process(pipe: Connection) -> None:
    async def run() -> None:
        async with _local_server() as origin:
            pipe.send(origin.port)
            try:
                await asyncio.to_thread(pipe.recv)
            except EOFError:
                return
            pipe.send(origin.requests)

    # 客户端提前达到正文数量后会取消余下连接。服务端使用 selector 处理此类断连，
    # 避免 Windows Proactor 在对端复位后再次调用 shutdown。被测客户端保留宿主默认循环。
    with pipe, asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(run())


async def _receive(pipe: Connection) -> int:
    if not await asyncio.to_thread(pipe.poll, 20):
        raise TimeoutError("本地基准服务未按时响应")
    return pipe.recv()


@asynccontextmanager
async def batch_server(*, isolated: bool):
    if not isolated:
        async with _local_server() as origin:
            yield origin
        return

    context = get_context("spawn")
    parent, child = context.Pipe()
    with parent, child:
        worker = context.Process(target=_serve_process, args=(child,), daemon=True)
        worker.start()
        child.close()
        try:
            origin = BatchOrigin(port=await _receive(parent))
            yield origin
            parent.send("stop")
            origin.requests = await _receive(parent)
        finally:
            parent.close()
            await asyncio.to_thread(worker.join, 5)
            if worker.is_alive():
                worker.terminate()
                await asyncio.to_thread(worker.join)
            exitcode = worker.exitcode
            worker.close()
        if exitcode:
            raise RuntimeError(f"本地基准服务异常退出（{exitcode}）")
