"""有界的 HTTP 响应流，压缩前后均执行字节预算。"""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator
import zlib

import brotli

_CHUNK_SIZE = 65536


class ResponseTooLarge(ValueError):
    """响应超过当前下载的体积限制。"""


class InvalidEncoding(ValueError):
    """不支持或损坏的 HTTP Content-Encoding。"""


async def iter_decoded(chunks: AsyncIterable[bytes], encoding: str | None, max_bytes: int) -> AsyncIterator[bytes]:
    codec = (encoding or "").strip().lower() or "identity"
    if codec not in {"identity", "gzip", "deflate", "br"}:
        raise InvalidEncoding("不支持该响应的压缩方式")
    inflater = zlib.decompressobj(zlib.MAX_WBITS | 16) if codec == "gzip" else None
    decoder = brotli.Decompressor() if codec == "br" else None
    prefix = b""
    wire = decoded = 0
    try:
        async for chunk in chunks:
            if not chunk:
                continue
            wire += len(chunk)
            if wire > max_bytes:
                raise ResponseTooLarge("下载内容过大")
            if codec == "identity":
                yield chunk
                continue
            if codec == "deflate" and inflater is None:
                # 部分站点发送无 zlib 头的原始 DEFLATE。两个头字节也可能跨块。
                chunk = prefix + chunk
                if len(chunk) < 2:
                    prefix = chunk
                    continue
                wrapped = chunk[0] & 15 == 8 and int.from_bytes(chunk[:2], "big") % 31 == 0
                inflater = zlib.decompressobj(zlib.MAX_WBITS if wrapped else -zlib.MAX_WBITS)
            while True:
                limit = min(_CHUNK_SIZE, max_bytes - decoded + 1)
                if decoder is not None:
                    # Brotli 可暂存输入，达到输出上限后须用空输入继续排空。
                    block = decoder.process(chunk, limit)
                    chunk = b""
                    more = not decoder.is_finished() and (len(block) >= limit or not decoder.can_accept_more_data())
                elif inflater is not None:
                    block = inflater.decompress(chunk, limit)
                    if inflater.unused_data:
                        raise InvalidEncoding("压缩响应含多余数据")
                    chunk = inflater.unconsumed_tail
                    more = bool(chunk)
                else:
                    raise InvalidEncoding("未找到可用的响应解码器")
                decoded += len(block)
                if decoded > max_bytes:
                    raise ResponseTooLarge("解压后内容过大")
                if block:
                    yield block
                if not more:
                    break
    except (zlib.error, brotli.error) as exc:
        raise InvalidEncoding("响应解压失败") from exc
    if decoder is not None and not decoder.is_finished():
        raise InvalidEncoding("压缩响应不完整")
    if codec in {"gzip", "deflate"} and (inflater is None or not inflater.eof):
        raise InvalidEncoding("压缩响应不完整")
