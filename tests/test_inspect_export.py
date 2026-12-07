"""Verify the file-only header contract and isolated FFprobe argv."""

import json
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from deepfake.cli import main
from deepfake.outputs import inspect as inspection


@pytest.fixture
def video(tmp_path):
    filename = tmp_path / "synthetic-private.mp4"
    filename.write_bytes(b"for argv checks only")
    return filename


@pytest.fixture
def valid_headers():
    return {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "tags": {"comment": "not disclosed"}},
        "streams": [
            {"codec_name": "h264", "codec_type": "video", "width": 400, "height": 96,
             "avg_frame_rate": "30000/1001", "duration": "1.001"},
            {"codec_name": "aac", "codec_type": "audio"},
        ],
    }


def test_inspect_cli_probes_by_seekable_fd_and_reports_orderly_mismatch(video, valid_headers, monkeypatch, tmp_path):
    monkeypatch.setattr(inspection.shutil, "which", lambda tool: "/fixture/ffprobe")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "never-created"))
    calls = []

    def fake_probe(args, *, stdin, stdout, stderr, timeout, check):
        assert stdin.read() == video.read_bytes()
        assert args[args.index("-protocol_whitelist") + 1] == "fd"
        assert args[args.index("-enable_drefs") + 1] == "0"
        assert "-nofind_stream_info" in args
        assert "-count_frames" not in args and str(video) not in args
        assert args[-1] == "fd:" and timeout == 10
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, json.dumps(valid_headers).encode())

    monkeypatch.setattr(inspection.subprocess, "run", fake_probe)
    runner = CliRunner()
    cmd = ["inspect-export", str(video), "--expect-width", "400", "--expect-height", "96"]
    matched = runner.invoke(main, [*cmd, "--expect-fps", "30000/1001"])
    assert matched.exit_code == 0, matched.output
    report = json.loads(matched.stdout)
    assert report["matches_expectations"] is True and report["audio_streams"] == 1
    mismatch = runner.invoke(main, [*cmd, "--expect-fps", "24"])
    assert mismatch.exit_code == 1 and not mismatch.stderr
    assert json.loads(mismatch.stdout)["differences"] == [{
        "field": "declared_frame_rate", "expected": "24/1", "actual": "30000/1001",
    }]
    assert "synthetic-private.mp4" not in matched.stdout and "not disclosed" not in matched.stdout
    assert len(calls) == 2 and not (tmp_path / "never-created").exists()
    bad_option = runner.invoke(main, [*cmd, "--expect-fps", "5/0"])
    assert bad_option.exit_code == 2 and len(calls) == 2


def test_inspect_rejects_unsafe_links_and_oversized_regular_files(video, monkeypatch):
    monkeypatch.setattr(inspection.shutil, "which", lambda _: pytest.fail("FFprobe invoked on invalid input"))
    link = video.with_name("alias.mp4")
    link.symlink_to(video)
    runner = CliRunner()
    result = runner.invoke(main, ["inspect-export", str(link)])
    assert result.exit_code == 1 and "regular files, not links" in result.stderr
    with video.open("r+b") as handle:
        handle.truncate(4 * 1024**3 + 1)
    result = runner.invoke(main, ["inspect-export", str(video)])
    assert result.exit_code == 1 and "no larger than 4 GiB" in result.stderr


@pytest.mark.parametrize("changed,error", [
    ({"codec_name": "vp9"}, "one H.264"),
    ({"width": 999_999}, "dimensions"),
    ({"duration": "NaN"}, "frame rate and duration"),
])
def test_inspect_does_not_accept_unusable_header_values(video, valid_headers, monkeypatch, changed, error):
    valid_headers["streams"][0].update(changed)
    monkeypatch.setattr(inspection, "_metadata", lambda path: valid_headers)
    with pytest.raises(ValueError, match=error):
        inspection.inspect_export(Path(video))
