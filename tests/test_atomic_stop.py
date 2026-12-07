"""Real CPU passthrough regressions at atomic export finalization."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("mode", "action"),
    [(mode, action) for mode in ("plain", "receipt", "bundle") for action in ("stop", "truncate")]
    + [("bundle", "collision"), ("bundle", "success"), ("bundle", "unexpected")],
)
def test_outcome_after_final_frame(tmp_path, monkeypatch, mode, action):
    ffmpeg = shutil.which("ffmpeg")
    probe = shutil.which("ffprobe")
    if not ffmpeg or not probe:
        pytest.skip("requires FFmpeg/FFprobe and libx264")
    source, swatch, output = (tmp_path / name for name in ("source.mp4", "swatch.png", "out.mp4"))
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x96:r=8:d=1",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            str(source),
        ],
        check=True,
        timeout=10,
    )
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=160x96",
            "-frames:v",
            "1",
            "-threads",
            "1",
            str(swatch),
        ],
        check=True,
        timeout=10,
    )
    source_before = source.read_bytes()
    tools = tmp_path / "tools"
    tools.mkdir()
    wrapper = tools / "ffmpeg"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        + """
import os
import subprocess
import sys
import time
from pathlib import Path

result = subprocess.run([os.environ["FIXTURE_FFMPEG"], *sys.argv[1:]], check=False)
if result.returncode != 0:
    sys.exit(result.returncode)
parent = Path(sys.argv[-1]).parent
if not (parent.name.startswith(".deepfake-export-") or
        (parent.name == "bundle" and parent.parent.name.startswith(".deepfake-bundle-"))):
    sys.exit(92)
Path(os.environ["FIXTURE_READY"]).write_text(sys.argv[-1])
deadline = time.monotonic() + 8
while time.monotonic() < deadline:
    if Path(os.environ["FIXTURE_RELEASE"]).exists():
        sys.exit(0)
    time.sleep(0.01)
sys.exit(93)
"""
    )
    wrapper.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FIXTURE_FFMPEG", ffmpeg)
    ready, release = tmp_path / "encoder-finished", tmp_path / "release"
    monkeypatch.setenv("FIXTURE_READY", str(ready))
    monkeypatch.setenv("FIXTURE_RELEASE", str(release))
    state = tmp_path / "private-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    state /= "deepfake"

    packaged = os.environ.get("DEEPFAKE_TEST_CLI")
    argv = [packaged] if packaged else [sys.executable, "-m", "deepfake"]
    bundle = tmp_path / "disclosed-export"
    if mode == "bundle":
        output = bundle / "video.mp4"
    sidecar = output.with_name(output.name + ".provenance.json")
    output_args = ["--atomic-bundle", str(bundle)] if mode == "bundle" else ["-o", str(output), "--atomic-export"]
    if mode == "receipt":
        output_args.append("--provenance")
    proc = subprocess.Popen(
        [
            *argv,
            "video",
            str(source),
            "-f",
            str(swatch),
            *output_args,
            "--consent-ack",
            "--backend",
            "passthrough",
            "--device",
            "cpu",
            "--encoder",
            "libx264",
            "--watermark",
            "--no-frame-gen",
            "--no-preview",
            "--hide-metrics",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        while (not ready.is_file() or not ready.stat().st_size) and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if not ready.is_file():
            release.touch()
            raise AssertionError(("writer did not finish the staged encode", proc.communicate(timeout=5)))
        stage = Path(ready.read_text())
        assert stage.is_file() and tmp_path in stage.parents and not output.exists()
        if mode == "bundle":
            assert not bundle.exists()
        decoded = subprocess.check_output(
            [
                probe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(stage),
            ],
            text=True,
            timeout=5,
        )
        assert decoded.strip() == "8"
        active = json.loads((state / "session.json").read_text())
        assert active["active"] and active["state"] == "processing"
        if action == "truncate":
            # The real encoder produced 8 frames and succeeded, but a worker
            # that hands back a truncated stage must not publish a receipt.
            with stage.open("r+b") as file:
                file.truncate(stage.stat().st_size - 12)
        elif action == "collision":
            # A pre-existing empty directory is the one ordinary rename
            # would silently replace; test exactly this no-replace edge.
            bundle.mkdir()
            competitor = bundle.stat().st_ino
        elif action == "unexpected":
            (stage.parent / "unplanned").write_bytes(b"fixture-only extra file")
        elif action == "stop":
            inbox = state / "controls"
            inbox.mkdir(mode=0o700)
            entry = inbox / "owned-stop.tmp"
            entry.write_text(
                json.dumps(
                    {
                        "protocol_version": 1,
                        "session_id": active["session_id"],
                        "cmd": "stop",
                    }
                )
            )
            entry.rename(entry.with_suffix(".json"))
        release.touch()
        stdout, stderr = proc.communicate(timeout=8)
    finally:
        release.touch(exist_ok=True)
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5)
    if action == "success":
        from hashlib import sha256

        assert proc.returncode == 0, stderr
        assert {entry.name for entry in bundle.iterdir()} == {"video.mp4", "video.mp4.provenance.json"}
        assert bundle.stat().st_mode & 0o777 == 0o700
        assert sidecar.stat().st_mode & 0o777 == 0o600
        report, record = json.loads(stdout), json.loads(sidecar.read_text())
        assert report["atomic_bundle"] is True and report["provenance"] == record
        assert record["sha256"] == sha256(output.read_bytes()).hexdigest()
        assert record["bytes"] == output.stat().st_size
        verified = subprocess.run([*argv, "verify-export", str(output)], capture_output=True, text=True, timeout=5)
        assert verified.returncode == 0 and json.loads(verified.stdout)["matches"], verified.stderr
        check_packaged_bundle(argv, bundle, output, sidecar, record, tmp_path, monkeypatch)
        if shutil.which("openssl"):
            check_bundle_signature(argv, bundle, sidecar, record["sha256"], tmp_path)
    else:
        diagnostic = {
            "stop": "cancelled",
            "truncate": "invalid finalized mp4",
            "collision": "atomic bundle publication refused",
            "unexpected": "unexpected entries",
        }[action]
        assert proc.returncode == 1 and not stdout and diagnostic in " ".join(stderr.lower().split()), (
            proc.returncode,
            stdout,
            stderr,
        )
        assert not output.exists() and not sidecar.exists()
        if action == "collision":
            assert bundle.stat().st_ino == competitor and not list(bundle.iterdir())
        elif mode == "bundle":
            assert not bundle.exists()
    assert not list(tmp_path.glob(".deepfake-export-*"))
    assert not list(tmp_path.glob(".deepfake-bundle-*"))
    if action == "stop":
        assert not list(inbox.iterdir())
    assert source.read_bytes() == source_before
    final = json.loads((state / "session.json").read_text())
    assert not final["active"] and final["state"] == ("stopped" if action in {"stop", "success"} else "error")
    assert not (state / "session.pid").exists()


def check_packaged_bundle(argv, bundle, output, sidecar, record, tmp_path, monkeypatch):
    """Use the real verifier on the produced bundle and reject unsafe/tampered copies."""
    from hashlib import sha256

    original, receipt = output.read_bytes(), sidecar.read_bytes()
    pin = record["sha256"]
    for key in ("XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(key, str(tmp_path / "uninitialized" / key))

    def verify(path=bundle, digest=pin, diagnostic=None):
        result = subprocess.run(
            [*argv, "verify-bundle", str(path), "--expect-sha256", digest],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if diagnostic:
            assert result.returncode == 1 and not result.stdout, (result.returncode, result.stdout, result.stderr)
            assert diagnostic in " ".join(result.stderr.split()), result.stderr
            assert str(tmp_path) not in result.stderr and pin not in result.stderr
        else:
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout) == {
                "schema": 1,
                "matches": True,
                "layout": "deepfake-atomic-bundle",
                "expected_sha256_match": True,
                "bytes": len(original),
                "verification": "local structure and bytes only; unsigned receipt",
            }
        assert not (tmp_path / "uninitialized").exists()

    verify(digest=pin.upper())
    assert output.read_bytes() == original and sidecar.read_bytes() == receipt
    extra = bundle / "extra"
    extra.mkdir()
    verify(diagnostic="unexpected entry")
    extra.rmdir()
    alias = tmp_path / "linked-directory"
    alias.symlink_to(bundle, target_is_directory=True)
    verify(path=alias, diagnostic="could not safely read")
    path = tmp_path / "safe-external-copy.mp4"
    path.write_bytes(original)
    output.unlink()
    output.symlink_to(path)
    verify(diagnostic="regular files without links")
    output.unlink()
    os.link(path, output)
    verify(diagnostic="regular files without links")
    output.unlink()
    os.mkfifo(output)
    verify(diagnostic="regular files without links")
    output.unlink()
    good = bytearray(original)
    mdat = original.index(b"mdat")
    good[mdat + 8] ^= 1
    output.write_bytes(good)
    verify(diagnostic="video bytes do not match")
    new_hash = sha256(good).hexdigest()
    sidecar.write_text(json.dumps({**record, "sha256": new_hash}))
    verify(diagnostic="receipt does not match")
    broken = original[:-12]
    output.write_bytes(broken)
    broken_hash = sha256(broken).hexdigest()
    sidecar.write_text(json.dumps({**record, "sha256": broken_hash, "bytes": len(broken)}))
    verify(digest=broken_hash, diagnostic="incomplete MP4 structure")
    output.write_bytes(original)
    sidecar.write_bytes(receipt)
    verify()


def check_bundle_signature(argv, bundle, sidecar, pin, tmp_path):
    openssl = shutil.which("openssl")

    def keypair(label):
        private = tmp_path / f"{label}-private.pem"
        public = tmp_path / f"{label}-public.pem"
        subprocess.run(
            [openssl, "genpkey", "-algorithm", "ED25519", "-out", str(private)],
            capture_output=True,
            check=True,
            timeout=6,
        )
        private.chmod(0o600)
        subprocess.run(
            [openssl, "pkey", "-in", str(private), "-pubout", "-out", str(public)],
            capture_output=True,
            check=True,
            timeout=6,
        )
        return private, public

    private, public = keypair("ephemeral")
    _, wrong = keypair("unrelated")
    signature = tmp_path / "bundle.sig"
    assert not signature.exists()
    baseline = {entry.name: entry.read_bytes() for entry in bundle.iterdir()}

    def sign(out, key=private, env=None):
        return subprocess.run(
            [*argv, "sign-bundle", str(bundle), "--expect-sha256", pin, "--private-key", str(key), "-o", str(out)],
            capture_output=True,
            env=env,
            text=True,
            timeout=10,
        )

    def verify(key=public, path=signature, env=None):
        return subprocess.run(
            [
                *argv,
                "verify-bundle-signature",
                str(bundle),
                "--expect-sha256",
                pin,
                "--public-key",
                str(key),
                "--signature",
                str(path),
            ],
            capture_output=True,
            env=env,
            text=True,
            timeout=10,
        )

    assert sign(bundle / "unwanted.sig").returncode == 1
    private.chmod(0o644)
    assert sign(signature).returncode == 1 and not signature.exists()
    private.chmod(0o600)
    signed = sign(signature)
    assert signed.returncode == 0, signed.stderr
    assert json.loads(signed.stdout)["signature"] == "ed25519-detached-v1"
    raw = signature.read_bytes()
    assert len(raw) == 64 and signature.stat().st_mode & 0o777 == 0o600
    assert sign(signature).returncode == 1 and signature.read_bytes() == raw
    assert verify().returncode == 0
    assert verify(wrong).returncode == 1
    tampered = tmp_path / "tampered.sig"
    tampered.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    assert verify(path=tampered).returncode == 1
    sidecar.write_bytes(baseline[sidecar.name] + b"\n")
    assert verify().returncode == 1
    sidecar.write_bytes(baseline[sidecar.name])
    assert verify().returncode == 0
    no_openssl = {**os.environ, "PATH": str(tmp_path / "empty-path")}
    unavailable = tmp_path / "unavailable.sig"
    for result in (sign(unavailable, env=no_openssl), verify(env=no_openssl)):
        assert result.returncode == 1 and not result.stdout
        assert "trusted local OpenSSL with Ed25519 support is required" in result.stderr
    assert not unavailable.exists() and signature.read_bytes() == raw
    unsigned = subprocess.run(
        [*argv, "verify-bundle", str(bundle), "--expect-sha256", pin],
        capture_output=True, text=True, env=no_openssl, timeout=10,
    )
    assert unsigned.returncode == 0, unsigned.stderr
    assert {entry.name: entry.read_bytes() for entry in bundle.iterdir()} == baseline
    assert b"PRIVATE KEY" not in signed.stdout.encode() and str(private) not in signed.stdout
    assert not list(tmp_path.glob(".deepfake-signature-*"))


def test_stop_during_fsync_prevents_atomic_link(tmp_path, monkeypatch):
    from deepfake.outputs.atomic import atomic_mp4

    output = tmp_path / "out.mp4"
    real_fsync = os.fsync
    stopped = False

    def stop_during_sync(fd):
        nonlocal stopped
        real_fsync(fd)
        stopped = True

    monkeypatch.setattr(os, "fsync", stop_during_sync)
    with pytest.raises(InterruptedError, match="cancelled before publication"):
        with atomic_mp4(output, stop_requested=lambda: stopped) as stage:
            stage.write_bytes(b"synthetic stage bytes")
    assert stopped and not output.exists() and not list(tmp_path.glob(".deepfake-export-*"))


def _box(kind, payload):
    return (len(payload) + 8).to_bytes(4, "big") + kind + payload


def test_finalized_envelope_handles_extended_media_and_refuses_bad_shapes():
    from io import BytesIO

    from deepfake.outputs.atomic import _MAX_BOXES, _validate_staged_mp4

    ftyp = _box(b"ftyp", b"isom" + bytes(4))
    media = bytes.fromhex("00000001") + b"mdat" + (20).to_bytes(8, "big") + bytes(4)
    index = _box(b"moov", _box(b"mvhd", b"header") + _box(b"trak", b"track"))
    valid = ftyp + media + index
    _validate_staged_mp4(BytesIO(valid), len(valid))
    for broken in (
        valid[:-1],
        ftyp + media,
        ftyp + media + _box(b"moov", _box(b"free", b"unindexed")),
        valid + index,
        valid + _box(b"moof", b"fragment"),
        valid + bytes.fromhex("00000000") + b"mdat",
        _box(b"free", b"") * (_MAX_BOXES + 1) + valid,
    ):
        with pytest.raises(RuntimeError, match="invalid finalized MP4"):
            _validate_staged_mp4(BytesIO(broken), len(broken))


def test_bundle_destination_is_new_and_parent_must_exist(tmp_path):
    from deepfake.outputs.bundle import new_bundle_destination

    missing = tmp_path / "not-created" / "export"
    with pytest.raises(FileNotFoundError):
        new_bundle_destination(missing)
    assert not missing.parent.exists()

    existing = tmp_path / "existing"
    existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        new_bundle_destination(existing)
    assert existing.read_bytes() == b"keep"
    dangling = tmp_path / "link"
    dangling.symlink_to(missing)
    with pytest.raises(FileExistsError):
        new_bundle_destination(dangling)
    assert dangling.is_symlink()
