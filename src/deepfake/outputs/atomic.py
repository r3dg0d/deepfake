"""Publish a finalized offline MP4 without replacing an existing destination."""

from __future__ import annotations

import os
import stat
import struct
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

_MAX_BOXES = 4096


def _boxes(stream: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """Iterate explicitly sized boxes without reading media payloads."""
    for _ in range(_MAX_BOXES):
        if start == end:
            return
        if end - start < 8:
            break
        stream.seek(start)
        size, kind = struct.unpack(">I4s", stream.read(8))
        header = 8
        if size == 1:
            if end - start < 16:
                break
            size = struct.unpack(">Q", stream.read(8))[0]
            header = 16
        if size < header or size > end - start:
            break
        yield kind, start + header, start + size
        start += size
    if start != end:
        raise RuntimeError("invalid finalized MP4: truncated, unbounded or excessive boxes")


def _validate_staged_mp4(stream: BinaryIO, size: int) -> None:
    """Check the ordinary MP4 envelope written by the standard encoder."""
    seen = set()
    for kind, payload, end in _boxes(stream, 0, size):
        if kind == b"ftyp":
            if payload != 8 or end - payload < 8 or kind in seen:
                raise RuntimeError("invalid finalized MP4: unusable file type box")
            seen.add(kind)
        elif kind == b"mdat":
            if end > payload:
                seen.add(kind)
        elif kind == b"moov":
            if kind in seen:
                raise RuntimeError("invalid finalized MP4: duplicate movie index")
            children = {name for name, first, last in _boxes(stream, payload, end) if last > first}
            if not {b"mvhd", b"trak"} <= children:
                raise RuntimeError("invalid finalized MP4: movie header or track index missing")
            seen.add(kind)
        elif kind == b"moof":
            raise RuntimeError("invalid finalized MP4: fragmented output is not supported")
    if not {b"ftyp", b"mdat", b"moov"} <= seen:
        raise RuntimeError("invalid finalized MP4: type, media data or movie index missing")


def new_mp4_destination(path: Path) -> Path:
    if path.suffix.lower() != ".mp4":
        raise ValueError("atomic export requires an explicit .mp4 output")
    # Resolve parent only. An output symlink must count as occupied, not be followed.
    destination = path.parent.resolve(strict=True) / path.name
    if os.path.lexists(destination):
        raise FileExistsError(f"atomic export destination already exists: {destination}")
    return destination


def check_export_stop(stop_requested: Callable[[], bool] | None) -> None:
    if stop_requested is not None and stop_requested():
        raise InterruptedError("Video processing cancelled before publication")


def sync_finalized_mp4(staged: Path, *, stop_requested: Callable[[], bool] | None) -> None:
    check_export_stop(stop_requested)
    fd = os.open(staged, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            raise RuntimeError("encoder did not produce a complete output file")
        os.fsync(stream.fileno())
        check_export_stop(stop_requested)
        try:
            _validate_staged_mp4(stream, info.st_size)
        except struct.error as exc:
            raise RuntimeError("invalid finalized MP4: incomplete box header") from exc
        current = os.fstat(stream.fileno())
        if (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
            current.st_size,
            current.st_mtime_ns,
            current.st_ctime_ns,
        ):
            raise RuntimeError("invalid finalized MP4: staged bytes changed during validation")
    # The encoder and sync can block after the last frame's stop poll.
    # Recheck at the publication boundary while only a private stage exists.
    check_export_stop(stop_requested)


@contextmanager
def atomic_mp4(destination: Path, *, stop_requested: Callable[[], bool] | None = None) -> Iterator[Path]:
    """Stage privately on the same filesystem and publish with a no-clobber link."""

    destination = new_mp4_destination(destination)
    with tempfile.TemporaryDirectory(prefix=".deepfake-export-", dir=destination.parent) as folder:
        staged = Path(folder) / "output.mp4"
        # The encoder may truncate this temporary file, not the destination.
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
        yield staged
        sync_finalized_mp4(staged, stop_requested=stop_requested)
        try:
            os.link(staged, destination, follow_symlinks=False)
        except FileExistsError as exc:
            raise FileExistsError(f"atomic export destination already exists: {destination}") from exc
        except OSError as exc:
            raise RuntimeError(f"could not publish atomic export without overwriting: {exc}") from exc
