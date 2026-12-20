"""Geometric and normalized 2D landmark feature extraction for MediaPipe 21-point hands.

Produces a 68-dimensional feature vector from 21 hand landmarks using 2D (x, y)
geometry (immune to monocular MediaPipe depth-z jitter):
- 42 translation- and scale-invariant (x, y) coordinates
- 5 fingertip-to-wrist distances (normalized by 2D palm size)
- 5 tip-to-PIP extension ratios (tip_wrist / pip_wrist)
- 5 tip-to-MCP extension ratios (tip_wrist / mcp_wrist)
- 5 cosine flexion angles at finger middle joints (PIP/IP)
- 4 consecutive inter-fingertip distances (thumb-index pinch, etc.)
- 2 thumb-across-palm ratios (thumb-to-pinky-MCP / palm-width, thumb-to-middle-MCP)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

NUM_LANDMARKS = 21
NUM_FEATURES = 68

WRIST = 0
FINGERTIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]
FINGER_MCPS = [2, 5, 9, 13, 17]
FINGER_JOINTS = [
    (1, 2, 4),    # Thumb: CMC -> MCP -> TIP
    (5, 6, 8),    # Index: MCP -> PIP -> TIP
    (9, 10, 12),  # Middle: MCP -> PIP -> TIP
    (13, 14, 16), # Ring: MCP -> PIP -> TIP
    (17, 18, 20), # Pinky: MCP -> PIP -> TIP
]
INTER_TIP_PAIRS = [(4, 8), (8, 12), (12, 16), (16, 20)]


def get_feature_names() -> list[str]:
    """Return human-readable names for all 68 extracted features."""
    names: list[str] = []
    for idx in range(NUM_LANDMARKS):
        names.extend([f"lm{idx}_x", f"lm{idx}_y"])
    finger_names = ["thumb", "index", "middle", "ring", "pinky"]
    names.extend([f"tip_wrist_dist_{name}" for name in finger_names])
    names.extend([f"tip_pip_ratio_{name}" for name in finger_names])
    names.extend([f"tip_mcp_ratio_{name}" for name in finger_names])
    names.extend([f"joint_cos_{name}" for name in finger_names])
    names.extend([f"inter_tip_{a}_{b}" for a, b in INTER_TIP_PAIRS])
    names.extend(["thumb_pinky_palm_ratio", "thumb_mid_mcp_dist"])
    return names


def landmarks_to_array(landmarks: Sequence) -> np.ndarray:
    """Convert MediaPipe landmark objects or (21, 2)/(21, 3) array-like to float32 ndarray."""
    if isinstance(landmarks, np.ndarray):
        arr = landmarks.astype(np.float32, copy=True)
    elif len(landmarks) == NUM_LANDMARKS and hasattr(landmarks[0], "x"):
        arr = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    else:
        arr = np.asarray(landmarks, dtype=np.float32)

    if arr.ndim != 2 or arr.shape[0] != NUM_LANDMARKS or arr.shape[1] not in (2, 3):
        raise ValueError(f"Expected landmarks of shape (21, 2) or (21, 3), got {arr.shape}")
    return arr[:, :2]


def _cosine_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return cosine of 2D angle ABC in [-1, 1], invariant to scale and rotation."""
    v1 = a - b
    v2 = c - b
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-6:
        return 0.0
    cos_val = float(np.dot(v1, v2) / denom)
    return float(np.clip(cos_val, -1.0, 1.0))


def extract_features(landmarks: Sequence) -> np.ndarray:
    """Extract 68 translation-invariant, scale-normalized 2D geometric features."""
    pts = landmarks_to_array(landmarks)

    # 1. Translation invariance: center at wrist (landmark 0)
    centered = pts - pts[WRIST]

    # 2. Scale normalization using 2D palm length (wrist to middle MCP)
    palm_scale = float(np.linalg.norm(centered[9]))
    max_norm = float(np.max(np.linalg.norm(centered, axis=1)))
    scale = max(palm_scale, max_norm * 0.45, 1e-5)
    norm_pts = centered / scale

    # 3. Flattened normalized 2D coordinates (42 features)
    coord_features = norm_pts.flatten()

    # 4. Fingertip-to-wrist distances (5 features)
    tip_wrist_dists = np.array(
        [np.linalg.norm(norm_pts[tip]) for tip in FINGERTIPS],
        dtype=np.float32,
    )

    # 5. Tip-to-PIP wrist distance ratios (5 features)
    tip_pip_ratios = np.array(
        [
            np.linalg.norm(norm_pts[tip]) / (np.linalg.norm(norm_pts[pip]) + 1e-5)
            for tip, pip in zip(FINGERTIPS, FINGER_PIPS)
        ],
        dtype=np.float32,
    )

    # 6. Tip-to-MCP wrist distance ratios (5 features)
    tip_mcp_ratios = np.array(
        [
            np.linalg.norm(norm_pts[tip]) / (np.linalg.norm(norm_pts[mcp]) + 1e-5)
            for tip, mcp in zip(FINGERTIPS, FINGER_MCPS)
        ],
        dtype=np.float32,
    )

    # 7. Joint flexion cosines (5 features; closer to -1 means straight, +1 means curled)
    joint_cosines = np.array(
        [
            _cosine_angle(norm_pts[a], norm_pts[b], norm_pts[c])
            for a, b, c in FINGER_JOINTS
        ],
        dtype=np.float32,
    )

    # 8. Inter-fingertip distances (4 features; captures 'O' pinch vs spread)
    inter_tip_dists = np.array(
        [np.linalg.norm(norm_pts[a] - norm_pts[b]) for a, b in INTER_TIP_PAIRS],
        dtype=np.float32,
    )

    # 9. Thumb-across-palm invariance ratios (2 features)
    palm_width = float(np.linalg.norm(norm_pts[5] - norm_pts[17])) + 1e-5
    thumb_pinky_ratio = float(np.linalg.norm(norm_pts[4] - norm_pts[17])) / palm_width
    thumb_mid_mcp_dist = float(np.linalg.norm(norm_pts[4] - norm_pts[9]))
    thumb_palm_feats = np.array([thumb_pinky_ratio, thumb_mid_mcp_dist], dtype=np.float32)

    features = np.concatenate(
        [
            coord_features,
            tip_wrist_dists,
            tip_pip_ratios,
            tip_mcp_ratios,
            joint_cosines,
            inter_tip_dists,
            thumb_palm_feats,
        ]
    ).astype(np.float32)

    if features.shape[0] != NUM_FEATURES:
        raise RuntimeError(f"Expected {NUM_FEATURES} features, got {features.shape[0]}")
    return features
