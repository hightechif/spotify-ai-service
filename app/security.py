import re
import time
from collections import deque
from typing import Any, Dict, Optional


def mask_credential(val: Optional[str]) -> str:
    """Masks a sensitive credential or token string.

    Returns a truncated version preserving the first 6 and last 4 characters,
    or [REDACTED] if short or empty.
    """
    if not val:
        return ""
    s = str(val).strip()
    if len(s) <= 10:
        return "[REDACTED]"
    return f"{s[:6]}...***...{s[-4:]}"


SENSITIVE_KEYS = {
    "access_token",
    "token",
    "api_key",
    "secret",
    "client_secret",
    "password",
    "hf_token",
    "authorization",
}


def sanitize_tool_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Returns a shallow copy of tool arguments with sensitive keys masked."""
    sanitized: Dict[str, Any] = {}
    for k, v in args.items():
        if k.lower() in SENSITIVE_KEYS and isinstance(v, str):
            sanitized[k] = mask_credential(v)
        else:
            sanitized[k] = v
    return sanitized


BEARER_PATTERN = re.compile(r"Bearer\s+([a-zA-Z0-9_\-\.]{10,})", re.IGNORECASE)


def sanitize_log_message(msg: str) -> str:
    """Redacts bearer tokens and raw token strings from log messages and exception traces."""
    if not msg:
        return ""

    def replace_bearer(match: re.Match) -> str:
        token = match.group(1)
        return f"Bearer {mask_credential(token)}"

    return BEARER_PATTERN.sub(replace_bearer, msg)


class ConnectionRateLimiter:
    """In-memory sliding-window rate limiter per connection or client."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: deque[float] = deque()

    def check_and_record(self) -> bool:
        """Returns True if the request is allowed under rate limits, False otherwise."""
        now = time.time()
        # Purge timestamps outside sliding window
        while self._timestamps and (now - self._timestamps[0] > self.window_seconds):
            self._timestamps.popleft()

        if len(self._timestamps) >= self.max_requests:
            return False

        self._timestamps.append(now)
        return True

    @property
    def current_count(self) -> int:
        now = time.time()
        while self._timestamps and (now - self._timestamps[0] > self.window_seconds):
            self._timestamps.popleft()
        return len(self._timestamps)
