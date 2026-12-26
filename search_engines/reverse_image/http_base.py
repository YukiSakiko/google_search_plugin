"""反搜引擎只访问固定的服务商端点；外部图片下载由 public_fetch 负责。"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import aiohttp
from lxml import etree

from ...core.http import HttpTransport, ResponseTooLarge, read_limited, session_scope
from ...core.image_media import detect_image_mime_and_ext
from ...core.urls import is_http_url
from ...core.workers import WorkerPool
from .base import ReverseImageOutput

logger = logging.getLogger(__name__)

_DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class ProviderError(ValueError):
    """仅用于可向调用者展示的固定错误信息。"""


class ChallengeError(ProviderError):
    """服务要求登录或验证，暂停重复请求。"""


@dataclass(slots=True)
class VisualResponse:
    body: bytes
    redirect: str = ""


class HttpReverseImageEngine(ABC):
    engine: str
    label: str
    referer: str

    def __init__(
        self,
        *,
        enabled: bool = True,
        proxy: str | None = None,
        timeout: int = 20,
        language: str = "zh-CN",
        user_agent: str = "",
        transport: HttpTransport | None = None,
        workers: WorkerPool | None = None,
    ) -> None:
        self.enabled = enabled
        self.proxy = (proxy or "").strip() or None
        self.timeout = max(int(timeout or 20), 1)
        self.language = language.strip() or "zh-CN"
        primary = self.language.partition("-")[0]
        self._headers = {
            "User-Agent": user_agent or _DEFAULT_UA,
            "Accept-Language": self.language + (f",{primary};q=0.9" if primary != self.language else ""),
            "Referer": self.referer,
        }
        self._transport = transport
        self._workers = workers
        self._cooldown_until = 0.0
        self._closed = False

    async def request(
        self,
        session: aiohttp.ClientSession,
        url: str,
        *,
        params: dict[str, str] | None = None,
        form: aiohttp.FormData | None = None,
        max_bytes: int = 2 * 1024 * 1024,
    ) -> VisualResponse:
        async with session.request(
            "POST" if form is not None else "GET",
            url,
            params=params,
            data=form,
            headers=self._headers,
            proxy=self.proxy,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=self.timeout, sock_connect=min(self.timeout, 5)),
        ) as response:
            if response.status in (403, 429):
                raise ChallengeError(f"服务限制访问（HTTP {response.status}）")
            if response.status in (301, 302, 303, 307, 308):
                target = response.headers.get("Location", "").strip()
                if any(word in target.lower() for word in ("captcha", "challenge", "/login", "login.live.com")):
                    raise ChallengeError("需要登录或完成验证")
                if not target:
                    raise ProviderError("服务返回了无效的跳转")
                return VisualResponse(b"", target)
            if response.status != 200:
                raise ProviderError(f"请求失败（HTTP {response.status}）")
            return VisualResponse(await read_limited(response, max_bytes))

    async def search(
        self, *, image_bytes: bytes | None = None, image_url: str = "", max_results: int = 8
    ) -> ReverseImageOutput:
        if self._closed or not self.enabled:
            return ReverseImageOutput(engine=self.engine, error=f"{self.label} 识图未启用")
        if self._cooldown_until > time.monotonic():
            return ReverseImageOutput(engine=self.engine, captcha_triggered=True, error="服务处于冷却期")
        if image_bytes is not None and not detect_image_mime_and_ext(image_bytes)[0]:
            return ReverseImageOutput(engine=self.engine, error="不支持的图片格式")
        if not image_bytes and not is_http_url(image_url):
            return ReverseImageOutput(engine=self.engine, error="缺少有效的图片或链接")
        if max_results < 1:
            return ReverseImageOutput(engine=self.engine)
        try:
            async with asyncio.timeout(self.timeout), session_scope(self._transport) as session:
                return await self._search(session, image_bytes, image_url, max_results)
        except ChallengeError as exc:
            self._cooldown_until = time.monotonic() + 60
            return ReverseImageOutput(engine=self.engine, captcha_triggered=True, error=str(exc))
        except ProviderError as exc:
            error = str(exc)
        except TimeoutError:
            error = "请求超时"
        except ResponseTooLarge:
            error = "服务返回内容过大"
        except (aiohttp.ClientError, OSError, ValueError, TypeError, etree.LxmlError) as exc:
            # 网络异常可包含代理账号、带签名的图片 URL 或响应正文。
            logger.warning("%s 识图失败：%s", self.label, type(exc).__name__)
            error = "暂时无法读取识图结果"
        return ReverseImageOutput(engine=self.engine, error=error)

    @abstractmethod
    async def _search(
        self, session: aiohttp.ClientSession, image_bytes: bytes | None, image_url: str, max_results: int
    ) -> ReverseImageOutput: ...

    async def aclose(self) -> None:
        self._closed = True
