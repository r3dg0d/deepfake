"""Inspect decoded synthetic bundle frames through the installed CLI."""

import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest


@pytest.mark.parametrize(
    ("width", "height", "fps", "preset"),
    [(96, 160, 8, "balanced"), (32, 160, 8, "balanced"),
     (640, 480, 30, "latency"), (960, 540, 24, "balanced"), (1280, 720, 24, "quality")],
)
def test_synthetic_bundle_disclosure_fits_or_fails_closed(tmp_path, width, height, fps, preset):
    if not shutil.which("ffmpeg"):
        pytest.skip("requires FFmpeg")
    source, swatch, bundle = (tmp_path / name for name in ("source.mp4", "swatch.png", "bundle"))
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=gray:s={width}x{height}:r={fps}", "-frames:v", "8",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
    ], check=True, timeout=15)
    assert cv2.imwrite(str(swatch), np.full((64, 64, 3), 120, dtype=np.uint8))
    packaged = os.environ.get("DEEPFAKE_TEST_CLI")
    command = [packaged] if packaged else [sys.executable, "-m", "deepfake"]
    result = subprocess.run([
        *command, "video", str(source), "-f", str(swatch), "--atomic-bundle", str(bundle),
        "--consent-ack", "--backend", "passthrough", "--device", "cpu", "--encoder", "libx264",
        "--watermark", "--no-frame-gen", "--no-preview", "--hide-metrics", "--preset", preset,
    ], capture_output=True, text=True, timeout=20)
    if width == 32:
        assert result.returncode != 0
        assert "too small for the synthetic-media disclosure" in result.stderr
        assert not bundle.exists()
        return

    assert result.returncode == 0, result.stderr
    frame_bytes = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(bundle / "video.mp4"),
        "-f", "rawvideo", "-pix_fmt", "gray", "-threads", "1", "pipe:1",
    ], timeout=10)
    frames = np.frombuffer(frame_bytes, dtype=np.uint8).reshape(-1, height, width)
    assert len(frames) == 8
    labels = ("SYNTHETIC", "MEDIA") if width == 96 else ("SYNTHETIC MEDIA - disclosed demo",)
    scale = max(0.4, width / 1280 * 0.55)
    thickness = max(1, round(scale * 2))
    for word in labels:
        # Independently match the complete glyph sequence in each decoded frame.
        font = cv2.FONT_HERSHEY_SIMPLEX
        (word_width, text_height), baseline = cv2.getTextSize(word, font, scale, thickness)
        template = np.zeros((text_height + baseline + 4, word_width + 4), dtype=np.uint8)
        cv2.putText(template, word, (2, text_height + 2), font, scale, 220, thickness, cv2.LINE_AA)
        for frame in frames:
            similarity = cv2.matchTemplate(frame[-65:, :], template, cv2.TM_CCOEFF_NORMED).max()
            assert similarity > 0.8, f"{word} missing or clipped (similarity {similarity:.3f})"
