"""File-only tests of the batch contract, without model/enumerator capabilities."""

import hashlib
import json
import os

from click.testing import CliRunner

from deepfake.cli import main
from deepfake.outputs.provenance import sidecar_path


def _write_record(video, payload):
    sidecar_path(video).write_text(json.dumps({
        "schema": 1,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "disclosure": "synthetic-media-watermark-enabled-at-export",
    }))


def test_batch_reports_all_checks_in_order_without_revealing_paths(tmp_path, monkeypatch):
    local = tmp_path / "inputs"
    local.mkdir()
    fresh = tmp_path / "untouched-config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fresh))
    videos = [local / f"PRIVATE-{position}.mp4" for position in range(8)]
    payload = b"synthetic verifier bytes only"
    for video in videos:
        if video != videos[3]:
            video.write_bytes(payload)
        if video != videos[2]:
            _write_record(video, payload)
    videos[1].write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    sidecar_path(videos[4]).write_text('{"private_prompt":"DO NOT ECHO"}')
    videos[5].unlink()
    videos[5].symlink_to(videos[0])
    sidecar_path(videos[6]).unlink()
    os.mkfifo(sidecar_path(videos[6]))

    result = CliRunner().invoke(main, ["verify-exports", *map(str, videos)])
    assert result.exit_code == 1 and not result.stderr
    assert json.loads(result.stdout) == {
        "schema": 1,
        "all_match": False,
        "verification": "local bytes only; unsigned record",
        "results": [
            {"position": number, "status": status}
            for number, status in enumerate([
                "match", "mismatch", "missing_sidecar", "missing_video",
                "invalid_record", "unsafe_file", "unsafe_file", "match",
            ], start=1)
        ],
    }
    assert "PRIVATE" not in result.stdout and "DO NOT ECHO" not in result.stdout
    assert str(local) not in result.stdout
    assert not fresh.exists()
    assert sidecar_path(videos[4]).read_text() == '{"private_prompt":"DO NOT ECHO"}'


def test_batch_success_and_argument_limit(tmp_path):
    video = tmp_path / "fixture.mp4"
    payload = b"fixture"
    video.write_bytes(payload)
    _write_record(video, payload)
    args = ["verify-exports", str(video), str(video)]
    passed = CliRunner().invoke(main, args)
    assert passed.exit_code == 0 and not passed.stderr
    assert json.loads(passed.stdout)["all_match"] is True
    failure = CliRunner().invoke(main, ["verify-exports"] + [str(video)] * 17)
    assert failure.exit_code == 2 and not failure.stdout
    assert "between 1 and 16 explicit MP4 paths" in failure.stderr
