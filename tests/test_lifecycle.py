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
