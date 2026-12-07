"""An unsigned, local integrity and disclosure record for an offline MP4."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

_SCHEMA = 1
_DISCLOSURE = "synthetic-media-watermark-enabled-at-export"
_MAX_RECORD_BYTES = 4096
_MAX_BATCH_EXPORTS = 16
_VERIFICATION_SCOPE = "local bytes only; unsigned record"


class ExportVerificationError(ValueError):
    """A stable verification failure code with a diagnostic for single-file use."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def sidecar_path(video: Path) -> Path:
    if video.suffix.lower() != ".mp4":
        raise ExportVerificationError("invalid_input", "export provenance requires an .mp4 file")
    return video.with_name(video.name + ".provenance.json")


def require_new_sidecar(video: Path) -> None:
    if os.path.lexists(sidecar_path(video)):
        raise FileExistsError("export provenance sidecar already exists")


@contextmanager
def _open_regular(path: Path):
    mode = path.lstat().st_mode
    if not stat.S_ISREG(mode):
        raise ExportVerificationError("unsafe_file", "export video and sidecar must be regular files, not links")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ExportVerificationError("unsafe_file", "export video and sidecar must be regular files")
        yield stream


def _fingerprint(video: Path, *, expected_size: int | None = None) -> tuple[str, int]:
    with _open_regular(video) as stream:
        before = os.fstat(stream.fileno())
        if expected_size is not None and before.st_size != expected_size:
            raise ExportVerificationError("mismatch", "export video does not match the recorded size or SHA-256")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ExportVerificationError("changed_during_read", "export video changed while reading")
        return digest, before.st_size


def make_record(staged_video: Path) -> dict:
    """Measure the bytes staged by the disclosed atomic export path."""
    digest, size = _fingerprint(staged_video)
    if not size:
        raise ValueError("cannot record an empty export")
    return {"schema": _SCHEMA, "sha256": digest, "bytes": size, "disclosure": _DISCLOSURE}


def publish_record(video: Path, record: dict) -> None:
    """Acquire the sidecar name atomically; never replace another writer's record."""
    destination = sidecar_path(video)
    with tempfile.TemporaryDirectory(prefix=".deepfake-provenance-", dir=destination.parent) as folder:
        staged = Path(folder) / "record.json"
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(staged, destination)
        except FileExistsError as exc:
            raise FileExistsError("export provenance sidecar already exists") from exc


def _unique_keys(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise ValueError("duplicate field in export provenance sidecar")
        record[key] = value
    return record


def _normalize_sha256(value: str) -> str:
    if re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ExportVerificationError("invalid_checksum", "expected SHA-256 must contain exactly 64 hexadecimal digits")
    return value.lower()


def _parse_record(payload: bytes) -> dict:
    if len(payload) > _MAX_RECORD_BYTES:
        raise ExportVerificationError("invalid_record", "export provenance sidecar is too large")
    try:
        record = json.loads(payload, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError) as exc:
        raise ExportVerificationError("invalid_record", "invalid export provenance JSON") from exc
    if (
        not isinstance(record, dict) or set(record) != {"schema", "sha256", "bytes", "disclosure"}
        or type(record["schema"]) is not int or record["schema"] != _SCHEMA
        or type(record["bytes"]) is not int or not 0 < record["bytes"] <= 2**63 - 1
        or not isinstance(record["sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None
        or record["disclosure"] != _DISCLOSURE
    ):
        raise ExportVerificationError("invalid_record", "invalid or unsupported export provenance record")
    return record


def verify_record(video: Path, *, expected_sha256: str | None = None) -> dict:
    """Check the unsigned record, optionally against an independently saved hash."""
    if expected_sha256 is not None:
        expected_sha256 = _normalize_sha256(expected_sha256)
    try:
        with _open_regular(sidecar_path(video)) as stream:
            record = _parse_record(stream.read(_MAX_RECORD_BYTES + 1))
    except FileNotFoundError as exc:
        raise ExportVerificationError("missing_sidecar", "export provenance sidecar not found") from exc
    if expected_sha256 is not None and record["sha256"] != expected_sha256:
        raise ExportVerificationError("unexpected_checksum", "export record does not match the independently expected SHA-256")
    try:
        digest, size = _fingerprint(video, expected_size=record["bytes"])
    except FileNotFoundError as exc:
        raise ExportVerificationError("missing_video", "export video not found") from exc
    if record["bytes"] != size or record["sha256"] != digest:
        raise ExportVerificationError("mismatch", "export video does not match the recorded size or SHA-256")
    report = {"matches": True, "record": record, "verification": _VERIFICATION_SCOPE}
    if expected_sha256 is not None:
        report["expected_sha256_match"] = True
    return report


def verify_batch(videos: Sequence[Path]) -> dict:
    """Check explicit paths independently, without reporting paths or sidecar data."""
    if not 1 <= len(videos) <= _MAX_BATCH_EXPORTS:
        raise ValueError(f"provide between 1 and {_MAX_BATCH_EXPORTS} explicit MP4 paths")
    results = []
    for position, video in enumerate(videos, start=1):
        try:
            verify_record(video)
        except ExportVerificationError as exc:
            status = exc.code
        except OSError:
            status = "unreadable"
        else:
            status = "match"
        results.append({"position": position, "status": status})
    return {
        "schema": 1,
        "all_match": all(item["status"] == "match" for item in results),
        "verification": _VERIFICATION_SCOPE,
        "results": results,
    }
