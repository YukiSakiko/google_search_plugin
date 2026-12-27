from functools import partial
import gzip
import unittest
import zlib

import brotli

from plugins.google_search_plugin.core.compression import InvalidEncoding, ResponseTooLarge, iter_decoded


async def chunks(data: bytes, step: int):
    for offset in range(0, len(data), step):
        yield data[offset : offset + step]


async def decode(raw, encoding, limit, step=65536):
    return b"".join([block async for block in iter_decoded(chunks(raw, step), encoding, limit)])


class CompressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_decodes_incrementally_including_split_headers(self):
        content = "网页数据内容".encode() * 55000
        for encoded, encoding in (
            (gzip.compress(content), "  GZip "),
            (zlib.compress(content), "deflate"),
            (zlib.compress(content, wbits=-15), "deflate"),
            (brotli.compress(content, quality=4), "br"),
        ):
            for step in (1, 65536):
                with self.subTest(encoding=encoding, step=step):
                    self.assertEqual(await decode(encoded, encoding, len(content), step), content)
                    with self.assertRaises(ResponseTooLarge):
                        await decode(encoded, encoding, len(content) - 1, step)
            with self.subTest(encoding=encoding), self.assertRaises(InvalidEncoding):
                await decode(encoded[:-1], encoding, len(content))

    async def test_aborts_large_expansion_before_reading_another_chunk(self):
        async def bomb(encoded):
            yield encoded
            self.fail("reader did not abort after the first chunk")

        for codec, compress in (("gzip", gzip.compress), ("br", partial(brotli.compress, quality=4))):
            encoded = compress(b"X" * 4_000_000)
            with self.subTest(codec=codec), self.assertRaises(ResponseTooLarge):
                async for _ in iter_decoded(bomb(encoded), codec, 64 * 1024):
                    pass

    async def test_bounds_identity_and_rejects_corrupt_or_unhandled_encoding(self):
        for encoding in (None, "", " ", "IDENTITY"):
            self.assertEqual(await decode(b"data", encoding, 4), b"data")
            with self.assertRaises(ResponseTooLarge):
                await decode(b"data", encoding, 3, 1)
        for encoding in ("zstd", "gzip, br", "br", "deflate", "gzip"):
            with self.subTest(encoding=encoding), self.assertRaises(InvalidEncoding):
                await decode(b"\xff" * 100, encoding, 1000)
