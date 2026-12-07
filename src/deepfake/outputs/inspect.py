"""Bounded, read-only header inspection for an ordinary offline MP4 export."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

from .provenance import _open_regular

_MAX_INPUT_BYTES = 4 * 1024**3
_MAX_REPORT_BYTES = 32 * 1024
_HEADER_SCOPE = "stream headers only; no decode, identity, disclosure or authenticity check"


def frame_rate(value: str) -> Fraction:
    if re.fullmatch(r"[0-9]{1,9}(?:/[1-9][0-9]{0,8})?", value) is None:
        raise ValueError("frame rate must be a positive integer or numerator/denominator")
    rate = Fraction(value)
    if not 0 < rate <= 240:
        raise ValueError("frame rate must be above 0 and no higher than 240")
    return rate


def _metadata(path: Path) -> dict:
    if path.suffix.lower() != ".mp4":
        raise ValueError("inspect-export requires a local .mp4 file")
    with _open_regular(path) as stream:
        original = os.fstat(stream.fileno())
        if not 0 < original.st_size <= _MAX_INPUT_BYTES:
            raise ValueError("inspect-export requires a nonempty file no larger than 4 GiB")
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            raise ValueError("FFprobe with seekable fd input is required")
        try:
            # Hand only the already-open regular file to FFprobe. No file/HTTP
            # protocol fallback, automatic container selection, external data
            # references, preview, or stream discovery that decodes packets.
            result = subprocess.run([
                ffprobe, "-v", "quiet",
                "-max_alloc", str(64 * 1024**2), "-max_streams", "8",
                "-probesize", "1048576", "-analyzeduration", "1000000",
                "-protocol_whitelist", "fd", "-f", "mov", "-fd", "0",
                "-enable_drefs", "0", "-use_absolute_path", "0", "-nofind_stream_info",
                "-show_entries", "format=format_name:stream=codec_name,codec_type,width,height,avg_frame_rate,duration",
                "-of", "json", "-i", "fd:",
            ], stdin=stream, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("FFprobe header inspection timed out") from exc
        current = os.fstat(stream.fileno())
        if (current.st_size, current.st_mtime_ns, current.st_ctime_ns) != (
            original.st_size, original.st_mtime_ns, original.st_ctime_ns,
        ):
            raise ValueError("export changed during header inspection")
    if result.returncode or len(result.stdout) > _MAX_REPORT_BYTES:
        raise ValueError("could not inspect MP4 headers (modern FFprobe with seekable fd input required)")
    try:
        metadata = json.loads(result.stdout)
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid FFprobe header report") from exc
    if not isinstance(metadata, dict):
        raise ValueError("invalid FFprobe header report")
    return metadata


def inspect_export(
    path: Path, *, width: int | None = None, height: int | None = None, fps: Fraction | None = None,
) -> dict:
    metadata = _metadata(path)
    container = metadata.get("format")
    streams = metadata.get("streams")
    if (
        not isinstance(container, dict) or not isinstance(container.get("format_name"), str)
        or "mp4" not in container["format_name"].split(",")
        or not isinstance(streams, list) or not 1 <= len(streams) <= 2
        or any(not isinstance(stream, dict) for stream in streams)
    ):
        raise ValueError("expected an MP4-family container with one video and at most one audio stream")
    video_tracks = [stream for stream in streams if stream.get("codec_type") == "video"]
    if (
        len(video_tracks) != 1
        or any(stream.get("codec_type") not in ("video", "audio") for stream in streams)
        or video_tracks[0].get("codec_name") != "h264"
    ):
        raise ValueError("expected one H.264 video stream and at most one audio stream")
    video = video_tracks[0]
    actual_width, actual_height = video.get("width"), video.get("height")
    if (
        type(actual_width) is not int or type(actual_height) is not int
        or not 1 <= actual_width <= 8192 or not 1 <= actual_height <= 8192
        or actual_width * actual_height > 33_554_432
    ):
        raise ValueError("video dimensions are missing or outside the inspection limits")
    try:
        actual_rate = frame_rate(video["avg_frame_rate"])
        raw_duration = video["duration"]
        if not isinstance(raw_duration, str):
            raise ValueError
        duration = float(raw_duration)
        if not math.isfinite(duration) or not 0 < duration <= 24 * 3600:
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("usable declared frame rate and duration are required") from exc

    fields = {
        "codec": "h264",
        "width": actual_width,
        "height": actual_height,
        "declared_frame_rate": f"{actual_rate.numerator}/{actual_rate.denominator}",
        "declared_duration_seconds": duration,
    }
    checks = (
        ("width", width, actual_width),
        ("height", height, actual_height),
        ("declared_frame_rate", fps, actual_rate),
    )
    differences = [
        {
            "field": name,
            "expected": f"{expected.numerator}/{expected.denominator}" if isinstance(expected, Fraction) else expected,
            "actual": fields[name],
        }
        for name, expected, actual in checks if expected is not None and expected != actual
    ]
    return {
        "schema": 1,
        "container": "mp4-family",
        "video": fields,
        "audio_streams": len(streams) - 1,
        "matches_expectations": not differences if any(value is not None for _, value, _ in checks) else None,
        "differences": differences,
        "inspection": _HEADER_SCOPE,
    }
