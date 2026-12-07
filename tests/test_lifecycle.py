import numpy as np
import pytest

from deepfake.framegen.settings import FrameGenSettings
from deepfake.pipeline import build_config


def test_startup_failure_releases_sink_and_engine(monkeypatch):
    import deepfake.realtime as module

    class Engine:
        closed = False
        def set_source(self, frame):
            raise RuntimeError("synthetic GPU initialization failure")
        def close(self):
            self.closed = True

    class Sink:
        closed = False
        def close(self):
            self.closed = True

    engine, sink = Engine(), Sink()
    monkeypatch.setattr(module, "create_engine", lambda cfg: engine)
    with pytest.raises(RuntimeError, match="GPU initialization"):
        module.run_realtime(None, None, sink, build_config(), FrameGenSettings(enabled=False),
                            source_fps=30, source_bgr=np.zeros((64, 64, 3), np.uint8))
    assert engine.closed and sink.closed


def test_live_metrics_percentiles_separate_generated_frames():
    from deepfake.realtime import LiveStats

    stats = LiveStats()
    stats.direct_latency_ms.extend(range(1, 101))
    snapshot = stats.snapshot(None)
    assert snapshot["generated_frames"] == 0
    assert snapshot["queue_depth"] == 0
    assert snapshot["latency_p95_ms"] == pytest.approx(95.0, abs=0.1)


def test_camera_disconnect_unblocks_consumer():
    from deepfake.realtime import CaptureThread, LiveStats

    class Camera:
        def read(self):
            raise OSError("camera disconnected")

    worker = CaptureThread(Camera(), (64, 64), LiveStats())
    worker.start()
    worker.join(timeout=1)
    assert worker.eof and worker.take(timeout=0.01) is None


def test_live_recording_duration_when_inference_drops_frames():
    from deepfake.outputs.sinks import LiveRecordingSink

    seen, now = [], [0.0]

    class Writer:
        def write(self, frame):
            seen.append(frame)
        def close(self):
            pass

    sink = LiveRecordingSink(Writer(), 10, clock=lambda: now[0])
    sink.write("first")
    now[0] = 0.4
    sink.write("second")
    assert seen == ["first", "first", "first", "first", "second"]
    assert sink.held_frames == 3
    assert len(seen) / 10 == pytest.approx(0.5)


def test_ffmpeg_nonzero_exit_without_stderr_is_an_error(monkeypatch, tmp_path):
    import io

    from deepfake.outputs import sinks

    stdin = io.BytesIO()
    files = []

    class FailedEncoder:
        def __init__(self, args, *, stdin, stderr):
            files.append(stderr)
            self.stdin = stream

        def wait(self, timeout):
            return 23

    stream = stdin
    monkeypatch.setattr(sinks.shutil, "which", lambda _: "/ffmpeg")
    monkeypatch.setattr(sinks.subprocess, "Popen", FailedEncoder)
    sink = sinks.FFmpegVideoSink(tmp_path / "out.mp4", 10, (64, 64), encoder="cpu")
    with pytest.raises(RuntimeError, match="exited 23"):
        sink.close()
    sink.close()
    assert stream.closed and files[0].closed


def test_ffmpeg_timeout_kills_and_reaps_encoder(monkeypatch, tmp_path):
    import io

    from deepfake.outputs import sinks

    events = []

    class HungEncoder:
        def __init__(self, args, **kwargs):
            self.stdin = io.BytesIO()

        def wait(self, timeout):
            events.append(timeout)
            if timeout == 60:
                raise sinks.subprocess.TimeoutExpired("ffmpeg", timeout)
            return -9

        def kill(self):
            events.append("kill")

    monkeypatch.setattr(sinks.shutil, "which", lambda _: "/ffmpeg")
    monkeypatch.setattr(sinks.subprocess, "Popen", HungEncoder)
    sink = sinks.FFmpegVideoSink(tmp_path / "out.mp4", 10, (64, 64), encoder="cpu")
    with pytest.raises(RuntimeError, match="did not finish"):
        sink.close()
    assert events == [60, "kill", 5]


def test_real_ffmpeg_finalizes_disclosed_synthetic_clip(tmp_path):
    import shutil
    import subprocess

    from deepfake.outputs.sinks import FFmpegVideoSink
    from deepfake.watermark import apply_watermark

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg tools unavailable")
    path = tmp_path / "synthetic.mp4"
    sink = FFmpegVideoSink(path, 8, (400, 96), encoder="cpu")
    blank = np.full((96, 400, 3), 70, dtype=np.uint8)
    disclosed = apply_watermark(blank)
    assert np.count_nonzero(disclosed != blank) > 500
    for _ in range(8):
        sink.write(disclosed)
    sink.close()
    sink.close()
    frame_count = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path),
    ], text=True, timeout=10)
    assert frame_count.strip() == "8"
