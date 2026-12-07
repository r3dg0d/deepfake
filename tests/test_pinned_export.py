"""Checksum pinning under coordinated synthetic media+record replacement."""

import hashlib
import json

from click.testing import CliRunner

from deepfake.cli import main
from deepfake.outputs import provenance


def make_fixture(video, payload, *, record=True):
    digest = hashlib.sha256(payload).hexdigest()
    video.write_bytes(payload)
    if record:
        provenance.sidecar_path(video).write_text(
            json.dumps(
                {
                    "schema": 1,
                    "sha256": digest,
                    "bytes": len(payload),
                    "disclosure": "synthetic-media-watermark-enabled-at-export",
                }
            )
        )
    return digest


def test_matching_pin_and_changed_pair(tmp_path, monkeypatch):
    video = tmp_path / "synthetic-fixture.mp4"
    config = tmp_path / "new-config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    pinned = make_fixture(video, b"original verification fixture")
    runner = CliRunner()
    args = ["verify-export", str(video)]
    ordinary = runner.invoke(main, args)
    assert ordinary.exit_code == 0 and "expected_sha256_match" not in json.loads(ordinary.stdout)
    result = runner.invoke(main, [*args, "--expect-sha256", pinned.upper()])
    assert result.exit_code == 0 and json.loads(result.stdout)["expected_sha256_match"] is True
    make_fixture(video, b"modified verification fixture")
    sidecar = provenance.sidecar_path(video)
    before = video.read_bytes(), sidecar.read_bytes()
    assert runner.invoke(main, args).exit_code == 0
    result = runner.invoke(main, [*args, "--expect-sha256", pinned])
    assert result.exit_code == 1 and not result.stdout
    assert "independently expected SHA-256" in " ".join(result.stderr.split())
    assert pinned not in result.stderr and str(video) not in result.stderr
    assert (video.read_bytes(), sidecar.read_bytes()) == before and not config.exists()


def test_valid_pin_still_checks_bytes_and_requires_record(tmp_path):
    video = tmp_path / "synthetic-fixture.mp4"
    pinned = make_fixture(video, b"fixture A")
    video.write_bytes(b"fixture B")
    args = ["verify-export", str(video), "--expect-sha256", pinned]
    runner = CliRunner()
    mismatch = runner.invoke(main, args)
    assert mismatch.exit_code == 1 and "recorded size or SHA-256" in " ".join(mismatch.stderr.split())
    provenance.sidecar_path(video).unlink()
    missing = runner.invoke(main, args)
    assert missing.exit_code == 1 and "sidecar not found" in missing.stderr
    invalid = runner.invoke(main, [*args[:-1], "f" * 63])
    assert invalid.exit_code == 2 and "64 hexadecimal digits" in " ".join(invalid.stderr.split())


def test_wrong_size_refuses_without_hashing_the_file(tmp_path, monkeypatch):
    video = tmp_path / "synthetic-fixture.mp4"
    pinned = make_fixture(video, b"small synthetic fixture")
    with video.open("ab") as stream:
        stream.truncate(2**30)

    def unexpected_read(*_args):
        raise AssertionError("must reject mismatched size before hashing")

    monkeypatch.setattr(provenance.hashlib, "file_digest", unexpected_read)
    result = CliRunner().invoke(main, ["verify-export", str(video), "--expect-sha256", pinned])
    assert result.exit_code == 1 and "recorded size or SHA-256" in " ".join(result.stderr.split())
