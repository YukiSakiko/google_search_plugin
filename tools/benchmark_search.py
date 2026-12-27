"""本地性能测试。--checkout 指定需要测量的可信插件源码快照。"""

from importlib import import_module
from pathlib import Path
import argparse
import asyncio
import json
import logging
import platform
import sys

from _bootstrap import bootstrap_plugin
from benchmarks import timer_resolution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite", choices=("cpu", "batch", "batch-server", "media", "faults", "soak", "lens", "transfers")
    )
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--cycles", type=int, default=1, help="soak 同一进程重复启动和卸载插件的轮数")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0 or args.cycles < 1:
        parser.error("样本数必须为正，预热次数不能为负")
    root = args.checkout.resolve()
    manifest = json.loads((root / "_manifest.json").read_text(encoding="utf-8"))
    logging.disable(logging.CRITICAL)
    bootstrap_plugin(root)
    config = import_module("plugins.google_search_plugin.config")
    if Path(config.__file__).resolve().parent != root:
        raise RuntimeError("载入的插件与指定快照不一致")
    args.legacy = not (root / "core" / "cache.py").exists()
    if args.legacy and args.suite in {"faults", "soak"}:
        parser.error("该快照尚无共享缓存、连接池及热重载接口，请使用 4.3.1 或更高版本运行此套件")
    if args.suite in ("batch", "batch-server", "media"):
        run = getattr(import_module("benchmarks.latency"), args.suite.split("-")[0])
    else:
        run = import_module(f"benchmarks.{args.suite}").run
    with timer_resolution():
        metrics = asyncio.run(run(args))
    report = {
        "version": manifest["version"],
        "suite": args.suite,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "unit": "ms",
        "warmup": args.warmup if args.suite not in ("faults", "soak") else None,
        "samples": args.samples if args.suite not in ("faults", "soak") else None,
        "metrics": metrics,
    }
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
