"""Windows 公网下载的系统解析器。取消等待时同时中止 WinSock 请求。"""

from __future__ import annotations

from threading import Event
import asyncio
import ctypes as ct
import socket
import time

_IO_PENDING = 997
_IN_PROGRESS = 10036
_WAIT_TIMEOUT = 258


class _Timeval(ct.Structure):
    _fields_ = [("seconds", ct.c_long), ("microseconds", ct.c_long)]


class _Overlapped(ct.Structure):
    _fields_ = [
        ("internal", ct.c_size_t),
        ("high", ct.c_size_t),
        ("offset", ct.c_uint32 * 2),
        ("event", ct.c_void_p),
    ]


class _Address(ct.Structure):
    pass


_Pointer = ct.POINTER(_Address)
_Address._fields_ = [
    ("flags", ct.c_int),
    ("family", ct.c_int),
    ("socktype", ct.c_int),
    ("protocol", ct.c_int),
    ("length", ct.c_size_t),
    ("canonical", ct.c_void_p),
    ("addr", ct.c_void_p),
    ("blob", ct.c_void_p),
    ("blob_length", ct.c_size_t),
    ("provider", ct.c_void_p),
    ("next", _Pointer),
]


def _bind(library, name, result, *args):
    func = getattr(library, name)
    func.argtypes = args
    func.restype = result
    return func


_ws = ct.WinDLL("ws2_32")
_kernel = ct.WinDLL("kernel32", use_last_error=True)
_create = _bind(_kernel, "CreateEventW", ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_wchar_p)
_close = _bind(_kernel, "CloseHandle", ct.c_int, ct.c_void_p)
_wait = _bind(_kernel, "WaitForSingleObject", ct.c_uint32, ct.c_void_p, ct.c_uint32)
_query = _bind(
    _ws,
    "GetAddrInfoExW",
    ct.c_int,
    ct.c_wchar_p,
    ct.c_wchar_p,
    ct.c_uint32,
    ct.c_void_p,
    _Pointer,
    ct.POINTER(_Pointer),
    ct.POINTER(_Timeval),
    ct.POINTER(_Overlapped),
    ct.c_void_p,
    ct.POINTER(ct.c_void_p),
)
_cancel = _bind(_ws, "GetAddrInfoExCancel", ct.c_int, ct.POINTER(ct.c_void_p))
_status = _bind(_ws, "GetAddrInfoExOverlappedResult", ct.c_int, ct.POINTER(_Overlapped))
_free = _bind(_ws, "FreeAddrInfoExW", None, _Pointer)


def _addresses(row: _Pointer) -> list[str]:
    addresses = []
    while row:
        record = row.contents
        if record.addr and record.family == socket.AF_INET and record.length >= 16:
            packed = ct.string_at(record.addr + 4, 4)
        elif record.addr and record.family == socket.AF_INET6 and record.length >= 28:
            packed = ct.string_at(record.addr + 8, 16)
        else:
            raise OSError("系统返回的网络地址无效")
        addresses.append(socket.inet_ntop(record.family, packed))
        row = record.next
    return addresses


def _finish(pending: _Overlapped, handle: ct.c_void_p, stopped: Event) -> int:
    while not stopped.is_set():
        state = _wait(pending.event, 50)
        if state == 0:
            return _status(ct.byref(pending))
        if state != _WAIT_TIMEOUT:
            break
    try:
        # 完成和取消可能同时发生，取消返回的句柄错误不能用作请求结束的依据。
        _cancel(ct.byref(handle))
    finally:
        # 优先等完成事件。事件失效时再查状态，不能提前释放系统仍在使用的缓冲。
        if _wait(pending.event, 100) != 0:
            while _status(ct.byref(pending)) == _IN_PROGRESS:
                time.sleep(0.01)
    raise OSError("已取消域名解析")


def _lookup(host: str, stopped: Event) -> list[str]:
    if stopped.is_set():
        return []
    name = ct.c_wchar_p(host)
    result = _Pointer()
    handle = ct.c_void_p()
    hints = _Address(socktype=socket.SOCK_STREAM)
    timeout = _Timeval(5, 0)
    pending = _Overlapped(event=_create(None, True, False, None))
    if not pending.event:
        raise ct.WinError(ct.get_last_error())
    try:
        status = _query(
            name,
            None,
            0,
            None,
            ct.byref(hints),
            ct.byref(result),
            ct.byref(timeout),
            ct.byref(pending),
            None,
            ct.byref(handle),
        )
        if status == _IO_PENDING:
            status = _finish(pending, handle, stopped)
        if status:
            raise socket.gaierror(status, "无法解析域名")
        return _addresses(result)
    finally:
        try:
            if result:
                _free(result)
        finally:
            _close(pending.event)


async def resolve(host: str) -> list[str]:
    # 直接取消 loop.getaddrinfo 只能取消协程，默认执行器仍会等到系统 DNS 超时。
    stopped = Event()
    try:
        return await asyncio.to_thread(_lookup, host, stopped)
    finally:
        stopped.set()
