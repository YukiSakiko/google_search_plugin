"""Google 网页搜索与识图共同使用的语言和内部域名。"""

import re

GOOGLE_SEARCH_DOMAINS = (
    "google.com",
    "google.co.jp",
    "google.com.hk",
    "google.com.tw",
    "google.co.uk",
    "google.co.kr",
    "google.de",
    "google.fr",
)
GOOGLE_INTERNAL_HOSTS = (*GOOGLE_SEARCH_DOMAINS, "gstatic.com", "googleapis.com", "googleusercontent.com", "g.co")


def normalize_google_language(lang: str) -> str:
    tag = (lang or "").strip().replace("_", "-")
    if not re.fullmatch(r"[a-zA-Z]{2,3}(?:-[a-zA-Z]{4})?(?:-(?:[a-zA-Z]{2}|[0-9]{3}))?", tag):
        return "zh-CN"
    primary, *parts = tag.split("-")
    return "-".join([primary.lower(), *(part.title() if len(part) == 4 else part.upper() for part in parts)])
