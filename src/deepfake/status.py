"""Read-only, allowlisted status for the CLI and desktop display."""

from __future__ import annotations

import math
import time
from typing import Any

from .ipc import PROTOCOL_VERSION, process_instance, read_json, state_dir

_MAX_AGE_S = 10.0
_ACTIVE = frozenset({"starting", "running", "processing", "paused", "stopping"})
_TERMINAL = frozenset({"stopped", "error"})


def _count(value: object) -> int | None:
    # Restrict to the integer range representable exactly by the desktop's JS.
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def session_status() -> dict[str, Any]:
    """Return only fields safe to display. Missing metrics are not zero."""
    status: dict[str, Any] = {
        "schema": 1,
        "state": "unavailable",
        "mode": None,
        "notice_acknowledged": None,
        "watermark": "unknown",
        "native_frames": None,
        "interpolated_frames": None,
    }
    root = state_dir(create=False)
    path = root / "session.json"
    if not path.is_file():
        status["state"] = "idle"
        return status
    raw = read_json(path)
    if not isinstance(raw, dict) or type(raw.get("protocol_version")) is not int or raw["protocol_version"] != PROTOCOL_VERSION:
        return status
    state = raw.get("state")
    if not isinstance(state, str):
        return status
    if state in _TERMINAL:
        status["state"] = state
        return status
    if state not in _ACTIVE:
        return status
    pid = raw.get("pid")
    token = raw.get("session_id")
    instance = raw.get("process_instance")
    timestamp = raw.get("ts")
    now = time.time()
    if (
        type(pid) is not int or pid <= 0
        or not isinstance(token, str) or not token
        or not isinstance(instance, str) or not instance
        or type(timestamp) not in (float, int)
        or not (now - _MAX_AGE_S <= timestamp <= now + 1)
        or not math.isfinite(timestamp)
    ):
        return status
    try:
        if (root / "session.pid").read_text(encoding="utf-8").splitlines() != [str(pid), token]:
            return status
    except (OSError, ValueError):
        return status
    if process_instance(pid) != instance:
        return status

    # Avoid showing a stale active sample during concurrent stop/session replacement.
    fresh = read_json(path)
    if not isinstance(fresh, dict) or any(
        fresh.get(key) != raw[key] for key in ("pid", "session_id", "process_instance", "state")
    ):
        return status
    mode = raw.get("mode")
    watermark = raw.get("watermark_enabled")
    notice = raw.get("consent_notice_acknowledged")
    status.update(
        state=state,
        mode=mode if mode in ("webcam", "virtualcam", "video") else None,
        notice_acknowledged=notice if type(notice) is bool else None,
        watermark="enabled" if watermark is True else "disabled" if watermark is False else "unknown",
        native_frames=_count(raw.get("keyframes")),
        interpolated_frames=_count(raw.get("generated_frames")),
    )
    return status
