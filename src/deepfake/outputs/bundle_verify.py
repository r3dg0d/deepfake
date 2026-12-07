"""Descriptor-anchored, bounded read-only checks for a portable export bundle."""

from __future__ import annotations

import hashlib
import os
import stat
import struct
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .atomic import _validate_staged_mp4
from .bundle import VIDEO_NAME
from .provenance import _MAX_RECORD_BYTES, ExportVerificationError, _normalize_sha256, _parse_record

_RECEIPT = VIDEO_NAME + ".provenance.json"
_MAX_VIDEO_BYTES = 4 * 1024**3


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink


@contextmanager
def _regular_child(directory: int, name: str):
    # O_PATH does not activate a device or block on a FIFO. Inspect the inode
    # first, then reopen that inode for reading, never following a child path.
    handle = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=directory)
    try:
        info = os.fstat(handle)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ExportVerificationError("unsafe_bundle", "bundle entries must be regular files without links")
        fd = os.open(f"/proc/self/fd/{handle}", os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            yield stream, info
    finally:
        os.close(handle)


def _verified_snapshot(path: Path, expected_sha256: str) -> tuple[dict, bytes]:
    expected = _normalize_sha256(expected_sha256)
    if sys.platform != "linux":
        raise ExportVerificationError("unsupported", "bundle verification requires Linux descriptor access")
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        before = os.fstat(directory)
        with os.scandir(directory) as entries:
            names = set()
            for entry in entries:
                if entry.name not in {VIDEO_NAME, _RECEIPT}:
                    raise ExportVerificationError("invalid_layout", "bundle contains an unexpected entry")
                names.add(entry.name)
        if names != {VIDEO_NAME, _RECEIPT}:
            raise ExportVerificationError("invalid_layout", "bundle must contain the canonical MP4 and receipt")
        with ExitStack() as checked:
            receipt, receipt_info = checked.enter_context(_regular_child(directory, _RECEIPT))
            video, video_info = checked.enter_context(_regular_child(directory, VIDEO_NAME))
            receipt_bytes = receipt.read(_MAX_RECORD_BYTES + 1)
            record = _parse_record(receipt_bytes)
            if record["sha256"] != expected:
                raise ExportVerificationError(
                    "unexpected_checksum", "bundle receipt does not match the independent SHA-256"
                )
            if not 0 < video_info.st_size <= _MAX_VIDEO_BYTES:
                raise ExportVerificationError("invalid_size", "bundle video must be nonempty and no larger than 4 GiB")
            if video_info.st_size != record["bytes"]:
                raise ExportVerificationError("mismatch", "bundle video size does not match the receipt")
            try:
                _validate_staged_mp4(video, video_info.st_size)
            except (RuntimeError, struct.error) as exc:
                raise ExportVerificationError("invalid_media", "bundle video has an incomplete MP4 structure") from exc
            video.seek(0)
            # Bound bytes read even if another process appends to this inode.
            digest = hashlib.sha256()
            remaining = video_info.st_size
            while remaining:
                chunk = video.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ExportVerificationError("changed_bundle", "bundle changed during verification")
                digest.update(chunk)
                remaining -= len(chunk)
            if digest.hexdigest() != expected:
                raise ExportVerificationError("mismatch", "bundle video bytes do not match the independent SHA-256")
            for name, stream, snapshot in ((VIDEO_NAME, video, video_info), (_RECEIPT, receipt, receipt_info)):
                current = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if _stamp(snapshot) != _stamp(current) or _stamp(snapshot) != _stamp(os.fstat(stream.fileno())):
                    raise ExportVerificationError("changed_bundle", "bundle changed during verification")
        if _stamp(before) != _stamp(os.fstat(directory)) or _stamp(before) != _stamp(path.lstat()):
            raise ExportVerificationError("changed_bundle", "bundle changed during verification")
        return {
            "schema": 1,
            "matches": True,
            "layout": "deepfake-atomic-bundle",
            "expected_sha256_match": True,
            "bytes": video_info.st_size,
            "verification": "local structure and bytes only; unsigned receipt",
        }, receipt_bytes
    finally:
        os.close(directory)


def verify_bundle(path: Path, expected_sha256: str) -> dict:
    report, _ = _verified_snapshot(path, expected_sha256)
    return report
