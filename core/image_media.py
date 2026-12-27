"""图片格式识别、像素校验与上传预处理。CPU 密集操作由调用方在线程中执行。"""

from __future__ import annotations

from io import BytesIO
from math import sqrt
import base64
import hashlib
import struct
import zlib

from PIL import Image, ImageOps

try:
    import pybase64
except ImportError:
    pybase64 = None

_MAX_PIXELS = 64_000_000
_UPLOAD_EDGE = 1280
_UPLOAD_BYTES = 256_000
_JPEG_TARGET = 250_000
_AVIF_BRANDS = (b"avif", b"avis")


def decode_base64(data: str) -> bytes:
    """大图优先使用释放 GIL 的原生解码。旧安装未同步依赖时仍严格校验输入。"""
    decoder = pybase64 if pybase64 is not None else base64
    return decoder.b64decode(data, validate=True)


def compute_image_hash(image_bytes: bytes) -> str:
    return hashlib.sha256(image_bytes).hexdigest()


def detect_image_mime_and_ext(image_bytes: bytes) -> tuple[str, str]:
    """只看文件头，用于提前丢弃网页、错误响应等；完整性仍需由解码器验证。"""
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "jpg"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif", "gif"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp", "webp"
    if image_bytes.startswith(b"BM"):
        return "image/bmp", "bmp"
    if image_bytes[4:8] == b"ftyp":
        major = image_bytes[8:12]
        if major in _AVIF_BRANDS:
            return "image/avif", "avif"
        if major in (b"mif1", b"msf1"):
            end = min(int.from_bytes(image_bytes[:4], "big"), len(image_bytes), 64)
            if any(image_bytes[i : i + 4] in _AVIF_BRANDS for i in range(16, end - 3, 4)):
                return "image/avif", "avif"
    return "", ""


class _TooManyPixels(ValueError):
    pass


def _encode_thumbnail(rgb: Image.Image) -> bytes:
    """优先保留分辨率和质量。高噪声图按实际编码字节数估算下次缩放比例。"""
    with BytesIO() as out:
        while True:
            rgb.save(out, "JPEG", quality=85)
            size = out.tell()
            if size < _JPEG_TARGET:
                return out.getvalue()
            # 文件头和图像细节不会严格按面积缩小，留出余量并保证每轮都缩小。
            edge = max(1, int(max(rgb.size) * 0.95 * sqrt(_JPEG_TARGET / size)))
            rgb.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            out.seek(0)
            out.truncate()


def _read_image(data: bytes, *, resize: bool) -> tuple[str, bytes]:
    mime, _ = detect_image_mime_and_ext(data)
    if not mime:
        raise ValueError("不是支持的图片格式")
    fmt = mime.partition("/")[2].upper()
    try:
        with BytesIO(data) as buf:
            # PNG 的 verify 检查块和 CRC，其他格式需要真正解码才能发现截断。
            if fmt == "PNG":
                with Image.open(buf, formats=[fmt]) as png:
                    png.verify()
                buf.seek(0)
            with Image.open(buf, formats=[fmt]) as picture:
                if picture.width * picture.height > _MAX_PIXELS:
                    raise _TooManyPixels("图片像素过多")
                if not resize or (len(data) <= _UPLOAD_BYTES and max(picture.size) <= _UPLOAD_EDGE):
                    picture.load()
                    return mime, data
                picture.thumbnail((_UPLOAD_EDGE, _UPLOAD_EDGE), Image.Resampling.LANCZOS)
                ImageOps.exif_transpose(picture, in_place=True)
                if picture.has_transparency_data:
                    with picture.convert("RGBA") as rgba, Image.new("RGB", picture.size, "white") as rgb:
                        rgb.paste(rgba, mask=rgba.getchannel("A"))
                        return "image/jpeg", _encode_thumbnail(rgb)
                if picture.mode == "RGB":
                    return "image/jpeg", _encode_thumbnail(picture)
                with picture.convert("RGB") as rgb:
                    return "image/jpeg", _encode_thumbnail(rgb)
    except _TooManyPixels:
        raise
    except (OSError, SyntaxError, ValueError, struct.error, zlib.error, Image.DecompressionBombError):
        # 离开异常处理块再抛出，避免 __context__ 持有解码器的像素缓冲。
        pass
    raise ValueError("无法读取图片文件") from None


def verify_image_data(data: bytes) -> str:
    """验证受支持的图片首帧并返回实际 MIME 类型。"""
    return _read_image(data, resize=False)[0]


def prepare_upload(data: bytes) -> bytes:
    """反搜只上传小图；大图缩放并应用 EXIF 方向，透明处铺白底。"""
    return _read_image(data, resize=True)[1]


def encode_image(data: bytes) -> tuple[str, str]:
    """给 Maisaka 返回原始字节，避免重编码破坏透明度或动画。"""
    mime = verify_image_data(data)
    if pybase64 is not None:
        return pybase64.b64encode_as_string(data), mime
    return base64.b64encode(data).decode("ascii"), mime
