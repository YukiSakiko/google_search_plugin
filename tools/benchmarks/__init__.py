"""离线基准，每次启动只载入一个版本。"""

from contextlib import contextmanager
from math import ceil
from time import perf_counter_ns
import gc
import sys
import tracemalloc


def stats(values):
    samples = sorted(values)
    if not samples:
        raise ValueError("基准没有有效样本")
    result = {f"p{n}": samples[ceil(len(samples) * n / 100) - 1] for n in (50, 95, 99)}
    return {**result, "max": samples[-1], "n": len(samples)}


def measure(fn, args):
    for _ in range(args.warmup):
        fn()
    gc.collect()
    durations = []
    for _ in range(args.samples):
        start = perf_counter_ns()
        fn()
        durations.append((perf_counter_ns() - start) / 1_000_000)
    # 分开计时和内存，避免 tracemalloc 对创建大量对象的路径施加额外惩罚。
    gc.collect()
    tracemalloc.start()
    try:
        fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {**stats(durations), "peak_bytes": peak}


@contextmanager
def timer_resolution():
    """Windows 默认计时粒度可能已超出心跳门槛，只在基准进程内临时请求 1 ms。"""
    if sys.platform != "win32":
        yield
        return
    from ctypes import WinDLL

    timer = WinDLL("winmm")
    if timer.timeBeginPeriod(1) != 0:
        raise RuntimeError("无法设置基准计时粒度")
    try:
        yield
    finally:
        timer.timeEndPeriod(1)
