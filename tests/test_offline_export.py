"""Offline CLI acceptance using only generated color bars and a geometric image."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from deepfake import cli
from deepfake.status import session_status


@pytest.fixture
def offline_command(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("requires FFmpeg and FFprobe")
    video, face, output = (tmp_path / name for name in ("colors.mp4", "geometric.png", "export.mp4"))
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=400x96:r=8:d=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ], check=True, timeout=15)
    image = np.full((96, 400, 3), 120, dtype=np.uint8)
    cv2.rectangle(image, (40, 30), (100, 60), (40, 160, 210), -1)
    assert cv2.imwrite(str(face), image)
    args = [
        "video", str(video), "-f", str(face), "-o", str(output), "--consent-ack", "--no-frame-gen",
        "--no-preview", "--hide-metrics", "--watermark", "--encoder", "libx264", "--device", "cpu",
    ]
    return args, video, output


def test_offline_real_cli_cpu_export(offline_command, monkeypatch):
    args, video, output = offline_command
    # Execute the actual registered module entry point with the real passthrough
    # engine, OpenCV decode, watermark and CPU FFmpeg writer. No identity model.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), *sys.path]))
    result = subprocess.run(
        [sys.executable, "-m", "deepfake", *args, "--backend", "passthrough"],
        check=False, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["source_frames"] == summary["keyframes"] == 8
    assert summary["generated_frames"] == 0
    decoded_count = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(output),
    ], text=True, timeout=10)
    assert decoded_count.strip() == "8"

    def read_first(path):
        cap = cv2.VideoCapture(str(path))
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        assert ok
        return frame.astype(np.int16)

    assert np.count_nonzero(np.abs(read_first(output) - read_first(video)) > 20) > 500
    assert session_status()["state"] == "stopped"


def test_experimental_cli_encoder_close_failure_emits_no_success(offline_command, monkeypatch):
    from deepfake.engines.experimental import adapters

    args, video, output = offline_command
    monkeypatch.setattr(adapters, "render", lambda *a, **kw: (video, {"fixture_render": True}))
    real_make_sink = cli._make_sink
    phases = []

    def make_sink(*a, **kw):
        encoder = real_make_sink(*a, **kw)

        class Encoder:
            def write(self, frame):
                encoder.write(frame)
            def close(self):
                encoder.close()
                phases.append("finalized")
                raise OSError("synthetic encoder finalization failure")

        return Encoder()

    monkeypatch.setattr(cli, "_make_sink", make_sink)
    experimental_args = [*args, "--engine", "experimental", "--mode", "head", "--model-backend", "personalive"]
    result = CliRunner().invoke(cli.main, experimental_args)
    assert result.exit_code == 1, result.output
    assert "synthetic encoder finalization failure" in result.output
    assert not result.stdout.strip()
    assert phases == ["finalized"]
    assert session_status()["state"] == "error"

    monkeypatch.setattr(cli, "_make_sink", real_make_sink)
    result = CliRunner().invoke(cli.main, experimental_args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["output_frames"] == 8
    assert output.is_file()
    assert session_status()["state"] == "stopped"


def test_invalid_framegen_setup_leaves_error_and_releases_session(offline_command):
    args, _, output = offline_command
    args = [arg for arg in args if arg != "--no-frame-gen"]
    flags = [*args, "--backend", "passthrough", "--output-fps", "1"]
    for _ in range(2):
        result = CliRunner().invoke(cli.main, flags)
        assert result.exit_code == 2, result.output
        assert "must exceed source rate" in result.output
        assert not result.stdout.strip()
        assert not output.exists()
        assert session_status()["state"] == "error"


def test_offline_zero_decoded_frames_does_not_open_output(offline_command, monkeypatch):
    from deepfake import realtime

    args, _, output = offline_command
    released = []

    class EmptyDecode:
        def get(self, prop):
            return 0
        def read(self):
            return False, None
        def release(self):
            released.append(True)

    monkeypatch.setattr(realtime, "open_capture", lambda name: EmptyDecode())
    output.write_bytes(b"existing fixture output")
    result = CliRunner().invoke(cli.main, [*args, "--backend", "passthrough"])
    assert result.exit_code == 1, result.output
    assert "No frames decoded" in result.output
    assert not result.stdout.strip()
    assert output.read_bytes() == b"existing fixture output"
    assert released == [True]
    assert session_status()["state"] == "error"


def test_atomic_real_cli_cpu_export_and_rejects_existing_target(offline_command, monkeypatch):
    args, _, output = offline_command
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), *sys.path]))
    command = [sys.executable, "-m", "deepfake", *args, "--backend", "passthrough", "--atomic-export"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["atomic_export"] is True
    assert summary["keyframes"] == 8 and summary["generated_frames"] == 0
    assert output.stat().st_mode & 0o777 == 0o600
    decoded = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(output),
    ], text=True, timeout=10)
    assert decoded.strip() == "8"
    saved = output.read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert repeated.returncode == 1 and "already exists" in repeated.stderr
    assert not repeated.stdout.strip()
    assert output.read_bytes() == saved
    assert not list(output.parent.glob(".deepfake-export-*"))


@pytest.mark.parametrize("late_collision", [False, True])
def test_atomic_real_encoder_does_not_publish_on_failure(offline_command, monkeypatch, late_collision):
    args, _, output = offline_command
    original_factory = cli._make_sink
    events = []

    def factory(sink_options, *a, **kw):
        staged = sink_options["output_video"]
        assert staged.parent.parent == output.parent
        assert staged.parent != output.parent
        assert staged.parent.stat().st_mode & 0o777 == 0o700
        assert not output.exists()
        encoder = original_factory(sink_options, *a, **kw)

        class ObservedEncoder:
            def write(self, frame):
                assert not output.exists()
                encoder.write(frame)

            def close(self):
                encoder.close()
                assert not output.exists() and staged.stat().st_size > 0
                events.append("encoded with no published output")
                if late_collision:
                    with output.open("xb") as stream:
                        stream.write(b"other writer wins")
                else:
                    raise OSError("injected encoder finalization failure")

        return ObservedEncoder()

    monkeypatch.setattr(cli, "_make_sink", factory)
    result = CliRunner().invoke(cli.main, [*args, "--backend", "passthrough", "--atomic-export"])
    expected = "already exists" if late_collision else "injected encoder finalization failure"
    assert result.exit_code == 1 and expected in result.stderr, result.output
    assert not result.stdout.strip()
    assert events == ["encoded with no published output"]
    assert not list(output.parent.glob(".deepfake-export-*"))
    if late_collision:
        assert output.read_bytes() == b"other writer wins"
    else:
        assert not output.exists()
    assert session_status()["state"] == "error"


def test_atomic_rejects_existing_symlink_and_disabled_disclosure(offline_command):
    args, _, output = offline_command
    target = output.with_name("missing.mp4")
    output.symlink_to(target)
    invocation = [*args, "--backend", "passthrough", "--atomic-export"]
    result = CliRunner().invoke(cli.main, invocation)
    assert result.exit_code == 1 and "already exists" in result.stderr
    assert output.is_symlink() and not target.exists()
    output.unlink()
    args = ["--no-watermark" if value == "--watermark" else value for value in invocation]
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 2 and "requires the synthetic-media watermark" in result.stderr
    assert not output.exists()


def test_provenance_real_cpu_cli_verifies_and_detects_tampering(offline_command, monkeypatch, tmp_path):
    args, _, output = offline_command
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(Path(__file__).resolve().parents[1] / "src"), *sys.path]))
    command = [sys.executable, "-m", "deepfake"]

    def invoke(*parameters):
        return subprocess.run([*command, *parameters], capture_output=True, text=True, timeout=20)

    result = invoke(*args, "--backend", "passthrough", "--atomic-export", "--provenance")
    assert result.returncode == 0, result.stderr
    sidecar = output.with_name(output.name + ".provenance.json")
    raw = sidecar.read_text()
    record = json.loads(raw)
    content = output.read_bytes()
    assert json.loads(result.stdout)["provenance"] == record == {
        "schema": 1,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "disclosure": "synthetic-media-watermark-enabled-at-export",
    }
    assert "geometric" not in raw and "color" not in raw and str(tmp_path) not in raw
    assert sidecar.stat().st_mode & 0o777 == 0o600
    frames = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(output),
    ], text=True, timeout=10)
    assert frames.strip() == "8"

    for key in ("XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(key, str(tmp_path / "verify-only" / key))

    valid = invoke("verify-export", str(output))
    assert valid.returncode == 0, valid.stderr
    assert json.loads(valid.stdout)["matches"] is True
    assert "unsigned" in json.loads(valid.stdout)["verification"]
    assert not (tmp_path / "verify-only").exists()

    output.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    altered = invoke("verify-export", str(output))
    assert altered.returncode == 1 and "does not match" in altered.stderr
    assert not altered.stdout.strip()
    output.unlink()
    absent = invoke("verify-export", str(output))
    assert absent.returncode == 1 and "video not found" in absent.stderr
    sidecar.unlink()
    output.write_bytes(content)
    absent = invoke("verify-export", str(output))
    assert absent.returncode == 1 and "sidecar not found" in absent.stderr


def test_provenance_rejects_malformed_or_preoccupied_sidecar(offline_command):
    args, _, output = offline_command
    sidecar = output.with_name(output.name + ".provenance.json")
    sidecar.write_text('{"schema":1,"private_path":"fixture"}')
    result = CliRunner().invoke(cli.main, ["verify-export", str(output)])
    assert result.exit_code == 1 and "invalid or unsupported" in result.stderr
    command = [*args, "--backend", "passthrough", "--provenance"]
    result = CliRunner().invoke(cli.main, command)
    assert result.exit_code == 2 and "requires --atomic-export" in result.stderr
    result = CliRunner().invoke(cli.main, [*command, "--atomic-export"])
    assert result.exit_code == 1 and "sidecar already exists" in result.stderr
    assert sidecar.read_text() == '{"schema":1,"private_path":"fixture"}'
    assert not output.exists()


def test_provenance_late_collision_keeps_finalized_video_and_other_sidecar(offline_command, monkeypatch):
    from deepfake.outputs import provenance

    args, _, output = offline_command
    sidecar = provenance.sidecar_path(output)
    publish = provenance.publish_record

    def publish_with_race(video, record):
        assert video == output and video.stat().st_size > 0
        with sidecar.open("xb") as stream:
            stream.write(b"another writer")
        return publish(video, record)

    monkeypatch.setattr(provenance, "publish_record", publish_with_race)
    result = CliRunner().invoke(cli.main, [*args, "--backend", "passthrough", "--atomic-export", "--provenance"])
    assert result.exit_code == 1 and "MP4 saved, but provenance sidecar was not published" in result.stderr
    assert not result.stdout.strip()
    assert sidecar.read_bytes() == b"another writer"
    assert output.is_file()
    assert not list(output.parent.glob(".deepfake-provenance-*"))
    assert session_status()["state"] == "error"
