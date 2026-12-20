"""Anatomical 3D hand-kinematic generator calibrated to real MediaPipe proportions.

Generates realistic 21-point MediaPipe-style hand landmarks for all 12 BdSL
classes across varied camera angles (yaw/pitch/roll), left/right hands, natural
finger flexion tolerances, and bone-ratio variation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BDSL_CLASSES, DATA_DIR, DATASET_CSV
from src.features import extract_features, get_feature_names


# Calibrated to real human MediaPipe hand proportions (wrist = [0, 0, 0])
PALM_BASES = {
    "thumb": np.array([-0.24, -0.22, -0.02], dtype=np.float32),
    "index": np.array([-0.23, -0.84, 0.00], dtype=np.float32),
    "middle": np.array([0.00, -0.90, 0.00], dtype=np.float32),
    "ring": np.array([0.21, -0.84, 0.01], dtype=np.float32),
    "pinky": np.array([0.39, -0.74, 0.02], dtype=np.float32),
}

BONE_LENGTHS = {
    "thumb": (0.28, 0.23, 0.20),
    "index": (0.37, 0.25, 0.19),
    "middle": (0.41, 0.28, 0.21),
    "ring": (0.38, 0.26, 0.20),
    "pinky": (0.29, 0.20, 0.17),
}

SPLAY_ANGLES = {
    "index": -0.15,
    "middle": 0.00,
    "ring": 0.13,
    "pinky": 0.26,
}


def _rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Build 3D Euler rotation matrix (radians)."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return mz @ my @ mx


def _build_finger_chain(
    base: np.ndarray,
    lengths: tuple[float, float, float],
    splay: float,
    curl: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (PIP, DIP, TIP) 3D points for index/middle/ring/pinky."""
    l1, l2, l3 = [length * rng.uniform(0.90, 1.10) for length in lengths]

    theta1 = curl * rng.uniform(1.25, 1.65) + rng.uniform(-0.10, 0.12)
    theta2 = theta1 + curl * rng.uniform(1.30, 1.65)
    theta3 = theta2 + curl * rng.uniform(0.70, 1.15)

    def step(angle: float, length: float, splay_scale: float) -> np.ndarray:
        dy = -np.cos(angle) * length
        dz = -np.sin(angle) * length
        dx = np.sin(splay) * length * splay_scale
        return np.array([dx, dy, dz], dtype=np.float32)

    p1 = base + step(theta1, l1, 1.0)
    p2 = p1 + step(theta2, l2, 0.7)
    p3 = p2 + step(theta3, l3, 0.4)
    return p1, p2, p3


def _build_thumb_chain(
    base: np.ndarray,
    extended: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (MCP, IP, TIP) 3D points calibrated to MediaPipe thumb geometry."""
    l1, l2, l3 = [length * rng.uniform(0.88, 1.12) for length in BONE_LENGTHS["thumb"]]
    if extended:
        # Extended outward (-X, -Y) away from palm
        d1 = np.array([-0.68, -0.68, -0.10], dtype=np.float32)
        d2 = np.array([-0.74, -0.62, -0.08], dtype=np.float32)
        d3 = np.array([-0.72, -0.66, -0.05], dtype=np.float32)
    else:
        # Swings inward from CMC across palm toward middle/ring MCP (natural human fold)
        d1 = np.array([0.28, -0.88, -0.14], dtype=np.float32)
        d2 = np.array([0.38, -0.80, -0.16], dtype=np.float32)
        d3 = np.array([0.52, -0.62, -0.12], dtype=np.float32)

    d1 += rng.normal(0, 0.08, size=3).astype(np.float32)
    d2 += rng.normal(0, 0.08, size=3).astype(np.float32)
    d3 += rng.normal(0, 0.08, size=3).astype(np.float32)

    p1 = base + d1 / np.linalg.norm(d1) * l1
    p2 = p1 + d2 / np.linalg.norm(d2) * l2
    p3 = p2 + d3 / np.linalg.norm(d3) * l3
    return p1, p2, p3


def _synthesize_pose(class_key: str, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a single 21x3 landmark skeleton for a given BdSL class."""
    pts = np.zeros((21, 3), dtype=np.float32)

    pts[1] = PALM_BASES["thumb"] + rng.normal(0, 0.018, 3).astype(np.float32)
    pts[5] = PALM_BASES["index"] + rng.normal(0, 0.018, 3).astype(np.float32)
    pts[9] = PALM_BASES["middle"] + rng.normal(0, 0.018, 3).astype(np.float32)
    pts[13] = PALM_BASES["ring"] + rng.normal(0, 0.018, 3).astype(np.float32)
    pts[17] = PALM_BASES["pinky"] + rng.normal(0, 0.018, 3).astype(np.float32)

    configs = {
        "0_shunno": (True, 0.45, 0.05, 0.05, 0.08),
        "1_ek": (False, 0.05, 0.94, 0.96, 0.96),
        "2_dui": (False, 0.05, 0.05, 0.95, 0.96),
        "3_tin": (False, 0.05, 0.05, 0.06, 0.96),
        "4_char": (False, 0.05, 0.05, 0.06, 0.08),
        "5_pach": (True, 0.05, 0.05, 0.06, 0.10),
        "6_chhoy": (True, 0.94, 0.96, 0.96, 0.06),
        "7_sat": (True, 0.05, 0.95, 0.96, 0.96),
        "8_aat": (True, 0.05, 0.05, 0.95, 0.96),
        "9_noy": (True, 0.05, 0.95, 0.96, 0.06),
        "10_valo": (True, 0.95, 0.96, 0.96, 0.96),
        "11_na": (False, 0.95, 0.96, 0.96, 0.96),
        "12_kharap": (True, 0.95, 0.96, 0.96, 0.96),
        "13_olpo": (False, 0.95, 0.96, 0.96, 0.05),
        "14_sahajjo": (False, 0.05, 0.96, 0.96, 0.05),
                # ============ ENGLISH ALPHABET A-Z (modified for uniqueness) ============
        "15_a": (False, 0.95, 0.95, 0.95, 0.70),   # fist, pinky half
        "16_b": (False, 0.05, 0.05, 0.05, 0.70),   # 3 straight + pinky half
        "17_c": (True,  0.70, 0.70, 0.70, 0.70),   # C-shape: all half, thumb out
        "18_d": (False, 0.05, 0.95, 0.95, 0.70),   # index straight + pinky half
        "19_e": (False, 0.70, 0.70, 0.70, 0.70),   # all half-curled
        "20_f": (True,  0.70, 0.05, 0.05, 0.70),   # OK + pinky half
        "21_g": (True,  0.05, 0.95, 0.95, 0.70),   # thumb + index + pinky half
        "22_h": (False, 0.05, 0.05, 0.95, 0.70),   # index+mid + pinky half
        "23_i": (False, 0.70, 0.95, 0.95, 0.05),   # pinky up + index half
        "24_j": (False, 0.70, 0.70, 0.95, 0.05),   # pinky up + index/mid half (static J)
        "25_k": (True,  0.05, 0.05, 0.95, 0.70),   # thumb+idx+mid + pinky half
        "26_l": (True,  0.05, 0.95, 0.70, 0.95),   # thumb+idx + ring half
        "27_m": (False, 0.70, 0.70, 0.70, 0.95),   # 3 fingers half + pinky curl
        "28_n": (False, 0.70, 0.70, 0.95, 0.95),   # 2 fingers half + ring/pinky curl
        "29_o": (True,  0.70, 0.70, 0.70, 0.95),   # thumb + all half + pinky curl
        "30_p": (True,  0.05, 0.70, 0.95, 0.95),   # thumb + index + middle half
        "31_q": (True,  0.70, 0.70, 0.95, 0.95),   # thumb + 2 fingers half + ring/pinky curl
        "32_r": (False, 0.05, 0.70, 0.95, 0.70),   # index + middle half + ring curl + pinky half
        "33_s": (False, 0.70, 0.95, 0.95, 0.70),   # index+pinky half, mid/ring curl
        "34_t": (True,  0.70, 0.70, 0.95, 0.70),   # thumb + idx+mid half + ring curl + pinky half
        "35_u": (False, 0.05, 0.05, 0.70, 0.95),   # index+mid straight + ring half
        "36_v": (False, 0.05, 0.05, 0.70, 0.70),   # index+mid straight + ring+pinky half
        "37_w": (True,  0.05, 0.05, 0.05, 0.95),   # thumb + 3 straight + pinky curl
        "38_x": (False, 0.70, 0.95, 0.95, 0.95),   # index half (hooked), rest curl
        "39_y": (True,  0.70, 0.95, 0.95, 0.05),   # thumb + pinky + index half
        "40_z": (True,  0.70, 0.95, 0.95, 0.70),   # thumb + index half + pinky half (static Z)
    }

    thumb_ext, c_idx, c_mid, c_rng, c_pnk = configs[class_key]

    if class_key == "0_shunno":
        pts[2] = pts[1] + np.array([-0.14, -0.22, -0.06], dtype=np.float32)
        pts[3] = pts[2] + np.array([0.02, -0.18, -0.10], dtype=np.float32)
        pts[4] = pts[3] + np.array([0.10, -0.12, -0.05], dtype=np.float32)

        pts[6] = pts[5] + np.array([-0.04, -0.26, -0.16], dtype=np.float32)
        pts[7] = pts[6] + np.array([-0.03, -0.06, -0.16], dtype=np.float32)
        pts[8] = pts[4] + rng.normal(0, 0.04, 3).astype(np.float32)
    else:
        pts[2], pts[3], pts[4] = _build_thumb_chain(pts[1], thumb_ext, rng)
        idx_curl = float(np.clip(c_idx + rng.uniform(-0.05, 0.14), 0.0, 1.05))
        pts[6], pts[7], pts[8] = _build_finger_chain(
            pts[5], BONE_LENGTHS["index"], SPLAY_ANGLES["index"], idx_curl, rng
        )

    for (mcp_i, name, base_curl) in [
        (9, "middle", c_mid),
        (13, "ring", c_rng),
        (17, "pinky", c_pnk),
    ]:
        # Allow realistic slight natural curl on open pinky/ring and varied closed curls
        jitter = rng.uniform(-0.05, 0.18) if base_curl < 0.3 else rng.uniform(-0.14, 0.08)
        curl = float(np.clip(base_curl + jitter, 0.0, 1.05))
        p1, p2, p3 = _build_finger_chain(
            pts[mcp_i], BONE_LENGTHS[name], SPLAY_ANGLES[name], curl, rng
        )
        pts[mcp_i + 1], pts[mcp_i + 2], pts[mcp_i + 3] = p1, p2, p3

    # Broad natural webcam tilt & yaw variations
    if class_key == "10_valo":
        rz = rng.uniform(0.55, 1.45)
    elif class_key == "12_kharap":
        # Thumbs-down: rotated downward (+Y)
        rz = rng.uniform(-2.65, -1.65)
    else:
        rz = rng.uniform(-0.42, 0.42)
    rx = rng.uniform(-0.34, 0.34)
    ry = rng.uniform(-0.55, 0.55)
    rot = _rotation_matrix(rx, ry, rz)
    pts = pts @ rot.T

    if rng.random() < 0.5:
        pts[:, 0] = -pts[:, 0]

    pts += rng.normal(0, 0.014, size=pts.shape).astype(np.float32)
    pts[:, 0] += rng.uniform(0.35, 0.65)
    pts[:, 1] += rng.uniform(0.65, 0.85)
    return pts


def generate_dataset(
    samples_per_class: int = 450,
    output_csv: Path = DATASET_CSV,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate and save the calibrated bootstrap BdSL landmark feature dataset."""
    rng = np.random.default_rng(seed)
    feature_names = get_feature_names()
    rows: list[dict] = []

    for cls in BDSL_CLASSES:
        key = cls["key"]
        for _ in range(samples_per_class):
            landmarks = _synthesize_pose(key, rng)
            feats = extract_features(landmarks)
            row = {name: float(val) for name, val in zip(feature_names, feats)}
            row["label"] = key
            row["source"] = "bootstrap"
            rows.append(row)

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(
        f"[OK] Generated {len(df)} bootstrap samples across {len(BDSL_CLASSES)} "
        f"BdSL classes -> {output_csv}"
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate bootstrap BdSL landmark dataset.")
    parser.add_argument("--samples-per-class", type=int, default=450)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    generate_dataset(samples_per_class=args.samples_per_class, seed=args.seed)


if __name__ == "__main__":
    main()
