"""Camera probing and hot-switching utilities (handles macOS virtual/continuity cams)."""

from __future__ import annotations

import platform
from typing import Optional

import cv2
import numpy as np


def _open_capture(index: int) -> cv2.VideoCapture:
    """Open VideoCapture using AVFoundation on macOS when available."""
    if platform.system() == "Darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def _probe_camera(index: int, warmup_frames: int = 8) -> tuple[Optional[cv2.VideoCapture], float]:
    """Open a camera index, read warmup frames, and return (cap, pixel_std)."""
    cap = _open_capture(index)
    if not cap.isOpened():
        cap.release()
        return None, -1.0

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_frame: Optional[np.ndarray] = None
    for _ in range(warmup_frames):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            last_frame = frame

    if last_frame is None:
        cap.release()
        return None, -1.0

    return cap, float(last_frame.std())


def open_working_camera(
    preferred_index: Optional[int] = None,
    max_index: int = 4,
) -> tuple[cv2.VideoCapture, int]:
    """Find and open the best non-blank webcam; supports explicit index override."""
    if preferred_index is not None:
        cap = _open_capture(preferred_index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            return cap, preferred_index
        cap.release()

    fallback_cap: Optional[cv2.VideoCapture] = None
    fallback_idx = 0

    for idx in range(max_index):
        cap, std_val = _probe_camera(idx)
        if cap is None:
            continue
        if std_val >= 2.0:
            if fallback_cap is not None:
                fallback_cap.release()
            return cap, idx
        if fallback_cap is None:
            fallback_cap = cap
            fallback_idx = idx
        else:
            cap.release()

    if fallback_cap is not None:
        return fallback_cap, fallback_idx

    raise RuntimeError(
        "Could not open any webcam. On macOS, check System Settings -> "
        "Privacy & Security -> Camera and allow VS Code / Terminal."
    )


def switch_next_camera(
    current_cap: cv2.VideoCapture,
    current_index: int,
    max_index: int = 4,
) -> tuple[cv2.VideoCapture, int]:
    """Release current camera and cycle to the next available camera index."""
    current_cap.release()
    for offset in range(1, max_index + 1):
        candidate = (current_index + offset) % max_index
        cap = _open_capture(candidate)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            return cap, candidate
        cap.release()
    return open_working_camera(preferred_index=current_index, max_index=max_index)
