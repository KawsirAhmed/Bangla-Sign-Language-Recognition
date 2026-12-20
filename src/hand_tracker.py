"""Unified MediaPipe Hand Landmark tracker and OpenCV skeleton renderer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20), # Palm & Pinky
]


@dataclass
class TrackedHand:
    """Container for a single detected hand's landmarks and bounding box."""

    landmarks: np.ndarray  # shape (21, 3) in normalized image coordinates
    handedness: str        # "Left" or "Right"
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels


class HandTracker:
    """Detects hand landmarks in RGB/BGR frames using MediaPipe Hands."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.6,
    ) -> None:
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "Installed mediapipe lacks mp.solutions. "
                "Please install mediapipe>=0.10.14,<0.10.30 in the project venv."
            )
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, bgr_frame: np.ndarray) -> list[TrackedHand]:
        """Run MediaPipe hand detection on a BGR OpenCV frame."""
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        detected: list[TrackedHand] = []
        if not results.multi_hand_landmarks:
            return detected

        handedness_list = results.multi_handedness or []
        for idx, hand_lms in enumerate(results.multi_hand_landmarks):
            pts = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
                dtype=np.float32,
            )
            xs = (pts[:, 0] * w).astype(int)
            ys = (pts[:, 1] * h).astype(int)
            pad = 18
            x1 = max(0, int(xs.min()) - pad)
            y1 = max(0, int(ys.min()) - pad)
            x2 = min(w - 1, int(xs.max()) + pad)
            y2 = min(h - 1, int(ys.max()) + pad)

            label = "Right"
            if idx < len(handedness_list) and handedness_list[idx].classification:
                label = handedness_list[idx].classification[0].label

            detected.append(
                TrackedHand(
                    landmarks=pts,
                    handedness=label,
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detected

    @staticmethod
    def draw_hand(
        frame: np.ndarray,
        hand: TrackedHand,
        color_line: tuple[int, int, int] = (80, 220, 140),
        color_joint: tuple[int, int, int] = (255, 255, 255),
        draw_bbox: bool = True,
    ) -> None:
        """Draw crisp 21-point hand skeleton and optional bounding box on frame."""
        h, w = frame.shape[:2]
        pts_px = [
            (int(hand.landmarks[i, 0] * w), int(hand.landmarks[i, 1] * h))
            for i in range(21)
        ]

        if draw_bbox:
            x1, y1, x2, y2 = hand.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (56, 189, 248), 2)

        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts_px[a], pts_px[b], color_line, 2, cv2.LINE_AA)

        for idx, (px, py) in enumerate(pts_px):
            radius = 5 if idx in (0, 4, 8, 12, 16, 20) else 3
            fill = (56, 189, 248) if idx in (4, 8, 12, 16, 20) else color_joint
            cv2.circle(frame, (px, py), radius, fill, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), radius, (20, 25, 35), 1, cv2.LINE_AA)

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._hands.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
