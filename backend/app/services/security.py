"""Security utilities — protect camera credentials in responses and logs."""
from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit


def sanitize_stream_url(url: str | None) -> str | None:
    """Redact user/password credentials from RTSP/HTTP camera URLs."""
    if not url:
        return url
    try:
        parts = urlsplit(url)
        if parts.username or parts.password:
            host = parts.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port = f":{parts.port}" if parts.port else ""
            netloc = f"***:***@{host}{port}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        pass
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        if "@" in rest:
            _, tail = rest.split("@", 1)
            return f"{scheme}://***:***@{tail}"
    return url
