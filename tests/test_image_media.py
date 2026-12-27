from io import BytesIO
from random import Random
from unittest.mock import patch
import base64
import struct
import unittest
import zlib

from PIL import Image

from plugins.google_search_plugin.core import image_media as media


def render_image(fmt="PNG", size=(64, 64), mode="RGB", **opts):
    with BytesIO() as buf, Image.new(mode, size) as picture:
        picture.save(buf, fmt, **opts)
        return buf.getvalue()


class ImageMediaTests(unittest.TestCase):
    def test_standard_and_native_base64_use_the_same_strict_format(self):
        original = render_image("PNG")
        expected = base64.b64encode(original).decode("ascii")
        for codec in (None, media.pybase64):
            with self.subTest(codec=codec), patch.object(media, "pybase64", codec):
                self.assertEqual(media.decode_base64(expected), original)
                self.assertEqual(media.encode_image(original), (expected, "image/png"))
                for invalid in ("AB!D", "AQ==AAAA", "非ASCII"):
                    with self.assertRaises(ValueError):
                        media.decode_base64(invalid)

    def test_small_images_keep_their_format_and_original_bytes(self):
        for fmt in ("JPEG", "PNG", "GIF", "WEBP", "BMP"):
            with self.subTest(fmt=fmt):
                data = render_image(fmt)
                self.assertIs(media.prepare_upload(data), data)
                encoded, mime = media.encode_image(data)
                self.assertEqual(base64.b64decode(encoded), data)
                self.assertEqual(mime, "image/" + fmt.lower())

    def test_truncated_images_are_rejected(self):
        for fmt in ("JPEG", "PNG", "WEBP", "BMP"):
            with self.subTest(fmt=fmt):
                data = render_image(fmt, (512, 512))
                for read in (media.verify_image_data, media.prepare_upload):
                    with self.assertRaisesRegex(ValueError, "无法读取图片文件"):
                        read(data[: len(data) // 2])

    def test_png_crc_is_checked_even_when_pixels_would_decode(self):
        corrupt = bytearray(render_image())
        corrupt[corrupt.index(b"IEND") - 5] ^= 1
        with self.assertRaisesRegex(ValueError, "无法读取图片文件"):
            media.verify_image_data(bytes(corrupt))

    def test_decoder_errors_do_not_escape_as_internal_exceptions(self):
        for error in (struct.error("bad"), zlib.error("bad"), Image.DecompressionBombError("bad")):
            with patch.object(Image, "open", side_effect=error), self.assertRaises(ValueError) as caught:
                media.verify_image_data(b"\xff\xd8\xff")
            self.assertIsNone(caught.exception.__cause__)
            self.assertIsNone(caught.exception.__context__)
            self.assertEqual(str(caught.exception), "无法读取图片文件")

    def test_pixel_limit_applies_before_thumbnail(self):
        with patch.object(media, "_MAX_PIXELS", 100):
            with self.assertRaisesRegex(ValueError, "像素过多"):
                media.prepare_upload(render_image("JPEG"))

    def test_thumbnail_is_bounded_and_transparent_pixels_turn_white(self):
        data = render_image(size=(4000, 3000), mode="RGBA")
        upload = media.prepare_upload(data)
        self.assertLess(len(upload), 250 * 1024)
        with Image.open(BytesIO(upload)) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertEqual(image.size, (1280, 960))
            self.assertEqual(image.getpixel((100, 100)), (255, 255, 255))

    def test_thumbnail_respects_original_orientation_without_sending_metadata(self):
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "metadata"
        upload = media.prepare_upload(render_image("JPEG", (1600, 800), exif=exif))
        with Image.open(BytesIO(upload)) as image:
            self.assertEqual(image.size, (640, 1280))
            self.assertFalse(image.getexif())

    def test_noisy_upload_is_strictly_limited_but_regular_search_keeps_the_original(self):
        with Image.frombytes("RGB", (1600, 1600), Random(42).randbytes(1600 * 1600 * 3)) as image, BytesIO() as out:
            image.save(out, "PNG")
            original = out.getvalue()
        self.assertGreater(len(original), 5 * 1024 * 1024)
        upload = media.prepare_upload(original)
        self.assertLess(len(upload), 250_000)
        with Image.open(BytesIO(upload)) as result:
            self.assertEqual((result.format, result.mode), ("JPEG", "RGB"))
            self.assertLessEqual(max(result.size), 1280)
            result.load()
        encoded, mime = media.encode_image(original)
        self.assertEqual(mime, "image/png")
        self.assertEqual(base64.b64decode(encoded), original)

    def test_avif_compatibility_brand_must_belong_to_ftyp(self):
        prefix = b"\0\0\0\x14ftypmif1\0\0\0\0"
        self.assertEqual(media.detect_image_mime_and_ext(prefix + b"avif"), ("image/avif", "avif"))
        self.assertEqual(media.detect_image_mime_and_ext(prefix + b"heicavif"), ("", ""))
