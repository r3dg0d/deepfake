"""Opt-in detached Ed25519 signature for an independently pinned local bundle."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .bundle_verify import _stamp, _verified_snapshot
from .provenance import ExportVerificationError, _normalize_sha256

_DOMAIN = b"deepfake-bundle-signature-v1\x00"
_ED25519_SPKI = bytes.fromhex("302a300506032b6570032100")


def _error(message: str) -> ExportVerificationError:
    return ExportVerificationError("invalid_signature", message)


@contextmanager
def _regular(path: Path, *, private: bool, max_size: int):
    handle = os.open(path, os.O_PATH | os.O_NOFOLLOW)
    try:
        info = os.fstat(handle)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= max_size:
            raise _error("key or signature must be a bounded regular file without links")
        if private and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
            raise _error("private key must be owned by the current user and inaccessible to group and others")
        yield handle
        if _stamp(info) != _stamp(os.fstat(handle)) or _stamp(info) != _stamp(path.lstat()):
            raise _error("key or signature changed during verification")
    finally:
        os.close(handle)


def _invoke(openssl: str, argv: list[str], fds: tuple[int, ...]) -> bytes:
    try:
        done = subprocess.run(
            [openssl, *argv],
            env={"OPENSSL_CONF": "/dev/null", "LC_ALL": "C"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            pass_fds=fds,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise _error("local OpenSSL signature operation unavailable") from exc
    if done.returncode:
        raise _error("OpenSSL rejected the signature or key")
    return done.stdout


def _openssl() -> str:
    openssl = shutil.which("openssl")
    if openssl is None:
        raise _error("trusted local OpenSSL with Ed25519 support is required")
    return openssl


def _fd(no: int) -> str:
    return f"/proc/self/fd/{no}"


def _check_key(openssl: str, key: int, *, public: bool) -> None:
    options = ["-pubin"] if public else ["-passin", "pass:"]
    der = _invoke(openssl, ["pkey", *options, "-in", _fd(key), "-pubout", "-outform", "DER"], (key,))
    if len(der) != len(_ED25519_SPKI) + 32 or not der.startswith(_ED25519_SPKI):
        raise _error("expected an Ed25519 key")


@contextmanager
def _message(bundle: Path, pin: str):
    expected = _normalize_sha256(pin)
    report, receipt = _verified_snapshot(bundle, expected)
    with tempfile.TemporaryFile() as message:
        message.write(_DOMAIN + bytes.fromhex(expected) + hashlib.sha256(receipt).digest())
        message.seek(0)
        yield report, message.fileno()


def sign_bundle(bundle: Path, pin: str, private_key: Path, signature: Path) -> dict:
    if not signature.name or signature.name in {".", ".."}:
        raise _error("choose a new detached signature path")
    signature = signature.parent.resolve(strict=True) / signature.name
    if signature.parent == bundle.resolve(strict=True):
        raise _error("store the detached signature outside the bundle")
    if os.path.lexists(signature):
        raise _error("signature destination already exists")
    openssl = _openssl()
    with _message(bundle, pin) as (report, message), _regular(private_key, private=True, max_size=32768) as key:
        _check_key(openssl, key, public=False)
        raw = _invoke(
            openssl,
            ["pkeyutl", "-sign", "-rawin", "-in", _fd(message), "-inkey", _fd(key), "-passin", "pass:"],
            (key, message),
        )
        if len(raw) != 64:
            raise _error("unexpected detached Ed25519 signature size")
    with tempfile.TemporaryDirectory(prefix=".deepfake-signature-", dir=signature.parent) as stage:
        staged = Path(stage) / "signature"
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(staged, signature, follow_symlinks=False)
        except FileExistsError as exc:
            raise _error("signature destination already exists") from exc
    return {
        **report,
        "signature": "ed25519-detached-v1",
        "verification": "detached signature written; key control only",
    }


def verify_signature(bundle: Path, pin: str, public_key: Path, signature: Path) -> dict:
    openssl = _openssl()
    with (
        _message(bundle, pin) as (report, message),
        _regular(public_key, private=False, max_size=32768) as key,
        _regular(signature, private=False, max_size=64) as detached,
    ):
        _check_key(openssl, key, public=True)
        if os.fstat(detached).st_size != 64:
            raise _error("unexpected detached Ed25519 signature size")
        _invoke(
            openssl,
            [
                "pkeyutl",
                "-verify",
                "-rawin",
                "-pubin",
                "-in",
                _fd(message),
                "-inkey",
                _fd(key),
                "-sigfile",
                _fd(detached),
            ],
            (key, message, detached),
        )
    return {
        **report,
        "signature": "ed25519-detached-v1",
        "verification": "signature matches supplied key; key control and byte integrity only",
    }
