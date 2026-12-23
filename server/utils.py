"""Common utilities: URL parsing, timestamp formatting, deep links, and logging."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

# Always log to stderr so MCP stdio JSON-RPC on stdout is never polluted.
logging.basicConfig(
    level=logging.INFO,
    format="[video-reader] %(levelname)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("video_reader")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

_BVID_RE = re.compile(r"(BV[0-9A-Za-z]{10})")
_AVID_RE = re.compile(r"(?:^|/)(av(\d+))(?:[/?#]|$)", re.IGNORECASE)
_YT_ID_RE = re.compile(r"^[0-9A-Za-z_-]{11}$")


class StderrYtdlpLogger:
    """Routes all yt-dlp internal messages strictly to stderr."""

    def debug(self, msg: str) -> None:
        if msg.startswith("[debug] "):
            return
        logger.debug(msg)

    def info(self, msg: str) -> None:
        logger.debug(msg)

    def warning(self, msg: str) -> None:
        logger.warning(msg)

    def error(self, msg: str) -> None:
        logger.error(msg)


@dataclass
class ResolvedVideoTarget:
    platform: str  # "youtube" | "bilibili" | "generic"
    canonical_url: str
    video_id: str
    part: int = 1
    video_key: str = ""

    def __post_init__(self) -> None:
        if not self.video_key:
            safe_id = re.sub(r"[^0-9A-Za-z_-]", "_", self.video_id)
            if self.platform == "bilibili":
                self.video_key = f"bilibili_{safe_id}_p{self.part}"
            else:
                self.video_key = f"{self.platform}_{safe_id}"


def format_timestamp(seconds: float | int | None) -> str:
    """Formats seconds into MM:SS or HH:MM:SS (uses int truncation consistent with deep-link ?t=)."""
    if seconds is None:
        return "00:00"
    val = float(seconds)
    if not math.isfinite(val) or val < 0:
        return "00:00"
    total = int(val)
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def parse_timestamp_str(ts: str) -> float:
    """Parses 'MM:SS', 'HH:MM:SS', or numeric seconds string into finite float seconds."""
    ts = ts.strip()
    if not ts:
        return 0.0
    if ":" not in ts:
        val = float(ts.rstrip("sS"))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite timestamp: {ts!r}")
        return val
    parts = [float(p) for p in ts.split(":")]
    if not all(math.isfinite(p) for p in parts):
        raise ValueError(f"Non-finite timestamp: {ts!r}")
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0.0


def build_timestamp_url(target: ResolvedVideoTarget, seconds: float | int) -> str:
    """Builds a clickable deep-link URL jumping directly to `seconds`."""
    val = float(seconds)
    sec = 0 if (not math.isfinite(val) or val < 0) else int(val)
    if target.platform == "youtube":
        return f"https://www.youtube.com/watch?v={target.video_id}&t={sec}s"
    if target.platform == "bilibili":
        if target.video_id.startswith("BV"):
            return f"https://www.bilibili.com/video/{target.video_id}/?p={target.part}&t={sec}"
        return f"{target.canonical_url}&t={sec}" if "?" in target.canonical_url else f"{target.canonical_url}?t={sec}"
    return target.canonical_url


def slugify(text: str, max_len: int = 48) -> str:
    """Creates a filesystem-safe Unicode slug preserving CJK characters."""
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", text.strip())
    cleaned = re.sub(r"\s+", "-", cleaned)
    cleaned = cleaned.strip("_-.")
    if not cleaned:
        cleaned = "untitled"
    return cleaned[:max_len]


def resolve_video_target(url_or_id: str, part: int = 1) -> ResolvedVideoTarget:
    """Normalizes a YouTube/Bilibili URL, short link (b23.tv / youtu.be), or bare BV/YouTube ID."""
    raw = url_or_id.strip()
    requested_part = max(1, int(part or 1))

    # 1. Bare Bilibili BVID (e.g. "BV1xx411c7mD")
    if _BVID_RE.fullmatch(raw):
        url = f"https://www.bilibili.com/video/{raw}/?p={requested_part}"
        return ResolvedVideoTarget(
            platform="bilibili",
            canonical_url=url,
            video_id=raw,
            part=requested_part,
        )

    # 2. Bare 11-char YouTube Video ID
    if _YT_ID_RE.fullmatch(raw) and not raw.lower().startswith("av"):
        return ResolvedVideoTarget(
            platform="youtube",
            canonical_url=f"https://www.youtube.com/watch?v={raw}",
            video_id=raw,
            part=1,
        )

    # 3. Ensure scheme if user omitted https://
    if not raw.startswith(("http://", "https://")):
        if any(d in raw for d in ("youtube.com", "youtu.be", "bilibili.com", "b23.tv")):
            raw = "https://" + raw

    # 4. Expand b23.tv short links
    parsed = urlparse(raw)
    host = (parsed.netloc or "").lower()
    if "b23.tv" in host:
        try:
            with httpx.Client(headers=DEFAULT_HEADERS, follow_redirects=True, timeout=10.0) as client:
                resp = client.get(raw)
                raw = str(resp.url)
                parsed = urlparse(raw)
                host = (parsed.netloc or "").lower()
        except Exception as exc:
            logger.warning("Failed to expand b23.tv short link %s: %s", raw, exc)

    qs = parse_qs(parsed.query)

    # 5. Bilibili URLs
    if "bilibili.com" in host or _BVID_RE.search(raw):
        if "p" in qs and part == 1:
            try:
                requested_part = max(1, int(qs["p"][0]))
            except (ValueError, IndexError):
                pass
        bv_match = _BVID_RE.search(raw)
        if bv_match:
            bvid = bv_match.group(1)
            canonical = f"https://www.bilibili.com/video/{bvid}/?p={requested_part}"
            return ResolvedVideoTarget(
                platform="bilibili",
                canonical_url=canonical,
                video_id=bvid,
                part=requested_part,
            )
        av_match = _AVID_RE.search(parsed.path)
        if av_match:
            avid_str = f"av{av_match.group(2)}"
            canonical = f"https://www.bilibili.com/video/{avid_str}/?p={requested_part}"
            return ResolvedVideoTarget(
                platform="bilibili",
                canonical_url=canonical,
                video_id=avid_str,
                part=requested_part,
            )

    # 6. YouTube URLs
    if "youtu.be" in host:
        yt_id = parsed.path.strip("/").split("/")[0]
        if yt_id:
            return ResolvedVideoTarget(
                platform="youtube",
                canonical_url=f"https://www.youtube.com/watch?v={yt_id}",
                video_id=yt_id,
                part=1,
            )
    if "youtube.com" in host:
        if "v" in qs and qs["v"]:
            yt_id = qs["v"][0]
            return ResolvedVideoTarget(
                platform="youtube",
                canonical_url=f"https://www.youtube.com/watch?v={yt_id}",
                video_id=yt_id,
                part=1,
            )
        path_parts = [p for p in parsed.path.split("/") if p]
        if len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed", "v"):
            yt_id = path_parts[1]
            return ResolvedVideoTarget(
                platform="youtube",
                canonical_url=f"https://www.youtube.com/watch?v={yt_id}",
                video_id=yt_id,
                part=1,
            )

    # 7. Generic fallback for any yt-dlp supported URL
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]
    return ResolvedVideoTarget(
        platform="generic",
        canonical_url=raw,
        video_id=digest,
        part=requested_part,
    )


def apply_cookie_opts(
    ydl_opts: dict[str, Any],
    cookies_from_browser: str = "",
    cookie_file: str = "",
) -> dict[str, Any]:
    """Attaches optional browser/file cookies to yt-dlp options."""
    opts = dict(ydl_opts)
    if cookie_file and Path(cookie_file).expanduser().exists():
        opts["cookiefile"] = str(Path(cookie_file).expanduser())
    elif cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser.strip().lower(),)
    return opts
