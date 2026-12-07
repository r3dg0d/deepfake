"""Atomically publish a finalized video and unsigned receipt as a new directory."""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .atomic import check_export_stop, sync_finalized_mp4
from .provenance import make_record, publish_record, sidecar_path

VIDEO_NAME = "video.mp4"


def _rename_noreplace(source: Path, destination: Path) -> None:
    if sys.platform != "linux":
        raise RuntimeError("atomic bundles require Linux renameat2 with no replacement")
    try:
        rename = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as exc:
        raise RuntimeError("atomic bundles require libc renameat2 with no replacement") from exc
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    # AT_FDCWD, RENAME_NOREPLACE. No check-then-rename fallback is safe.
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"atomic bundle publication refused: {os.strerror(code)}", destination)


def new_bundle_destination(path: Path) -> Path:
    if sys.platform != "linux":
        raise ValueError("atomic bundles require Linux")
    if not path.name or path.name in {".", ".."}:
        raise ValueError("choose a new bundle directory name")
    destination = path.parent.resolve(strict=True) / path.name
    if not destination.parent.is_dir():
        raise ValueError("bundle parent must be an existing directory")
    if os.path.lexists(destination):
        raise FileExistsError(f"atomic bundle destination already exists: {destination}")
    return destination


@dataclass
class BundleStage:
    video: Path
    record: dict | None = None


@contextmanager
def atomic_bundle(destination: Path, *, stop_requested: Callable[[], bool] | None = None) -> Iterator[BundleStage]:
    destination = new_bundle_destination(destination)
    with tempfile.TemporaryDirectory(prefix=".deepfake-bundle-", dir=destination.parent) as folder:
        staged = Path(folder) / "bundle"
        staged.mkdir(mode=0o700)
        video = staged / VIDEO_NAME
        video.touch(mode=0o600, exist_ok=False)
        result = BundleStage(video)
        yield result
        sync_finalized_mp4(video, stop_requested=stop_requested)
        record = make_record(video)
        check_export_stop(stop_requested)
        publish_record(video, record)
        if set(staged.iterdir()) != {video, sidecar_path(video)}:
            raise RuntimeError("atomic bundle staging contains unexpected entries")
        directory = os.open(staged, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        check_export_stop(stop_requested)
        _rename_noreplace(staged, destination)
        result.record = record
