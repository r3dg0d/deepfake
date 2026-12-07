"""Optional synthetic-media disclosure overlay."""

from __future__ import annotations

import numpy as np

# ASCII only: OpenCV's Hershey fonts render non-ASCII (e.g. an em dash) as "???".
DEFAULT_LABEL = "SYNTHETIC MEDIA - disclosed demo"
MINIMUM_SCALE = 0.4


def apply_watermark(
    frame_bgr: np.ndarray,
    text: str = DEFAULT_LABEL,
    *,
    enabled: bool = True,
) -> np.ndarray:
    if not enabled:
        return frame_bgr
    import cv2

    height, width = frame_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    preferred_scale = max(MINIMUM_SCALE, width / 1280 * 0.55)
    layouts = [(text,)]
    if text == DEFAULT_LABEL:
        layouts += [
            ("SYNTHETIC MEDIA", "disclosed demo"),
            ("SYNTHETIC", "MEDIA"),
        ]
    margin, padding, gap = 4, 4, 3
    for scale in dict.fromkeys((preferred_scale, MINIMUM_SCALE)):
        thickness = max(1, int(round(scale * 2)))
        for lines in layouts:
            sizes = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
            box_width = max(size[0] for size, _ in sizes) + 2 * padding
            box_height = sum(size[1] + baseline for size, baseline in sizes) + gap * (len(lines) - 1) + 2 * padding
            if box_width + 2 * margin > width or box_height + 2 * margin > height:
                continue
            out = frame_bgr.copy()
            top = height - margin - box_height
            cv2.rectangle(out, (margin, top), (margin + box_width - 1, height - margin - 1), (0, 0, 0), -1)
            y = top + padding
            for line, ((_, text_height), baseline) in zip(lines, sizes, strict=True):
                y += text_height
                cv2.putText(out, line, (margin + padding, y), font, scale, (220, 220, 220), thickness, cv2.LINE_AA)
                y += baseline + gap
            return out

    raise ValueError("Frame is too small for the synthetic-media disclosure")
