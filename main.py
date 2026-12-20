"""Unified entry point for the Real-Time Bangla Sign Language (BdSL) project.

Click 'Run Python File' in VS Code to start Real-Time Webcam Recognition
immediately, or pass --mode {predict, collect, train, test, menu}.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_VENV_PYTHON = _PROJECT_ROOT / ".venv" / "bin" / "python"
if (
    _VENV_PYTHON.exists()
    and os.environ.get("_BDSL_REEXEC") != "1"
    and Path(sys.prefix).resolve() != (_PROJECT_ROOT / ".venv").resolve()
):
    os.environ["_BDSL_REEXEC"] = "1"
    os.execv(str(_VENV_PYTHON), [str(_VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])

import argparse

import joblib
import numpy as np

from src.config import BDSL_CLASSES, MODEL_PATH
from src.features import extract_features
from src.generate_bootstrap_data import _synthesize_pose, generate_dataset
from src.train_model import train_and_evaluate


def run_offline_verification() -> None:
    """Verify feature extraction and model inference across all 12 classes without a webcam."""
    if not MODEL_PATH.exists():
        print("[INFO] Model missing; running training pipeline first...")
        train_and_evaluate()

    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    label_encoder = artifact["label_encoder"]
    rng = np.random.default_rng(2026)

    correct = 0
    total = 0
    print(f"\n=== Offline Pipeline Self-Test (All {len(BDSL_CLASSES)} BdSL Classes) ===")
    for cls in BDSL_CLASSES:
        key = cls["key"]
        cls_hits = 0
        trials = 25
        for _ in range(trials):
            landmarks = _synthesize_pose(key, rng)
            feats = extract_features(landmarks).reshape(1, -1)
            pred_idx = int(pipeline.predict(feats)[0])
            pred_key = str(label_encoder.inverse_transform([pred_idx])[0])
            if pred_key == key:
                cls_hits += 1
        correct += cls_hits
        total += trials
        print(f"  {cls['bangla']:18s} -> {cls_hits:2d}/{trials} ({cls_hits / trials * 100:.0f}%)")

    print(f"\n[OK] Overall Verification Accuracy: {correct}/{total} ({correct / total * 100:.2f}%)")


def interactive_menu() -> None:
    """Display friendly VS Code terminal menu."""
    print("\n============================================================")
    print("   Bangla Sign Language (BdSL) Real-Time Recognition System")
    print("============================================================")
    print("  1. Start Real-Time Webcam Recognition (Live Demo)")
    print("  2. Add New Custom Bangla Sign (নতুন শব্দ/অক্ষর শেখান)")
    print("  3. Collect / Calibrate Existing Gesture Data")
    print("  4. Regenerate Dataset & Train/Benchmark Models (RF/SVM/MLP)")
    print("  5. Run Offline Self-Test (No Webcam Required)")
    print("  0. Exit")
    print("============================================================")

    choice = input("Select an option [1-5, default=1]: ").strip() or "1"

    if choice == "1":
        from src.realtime_predict import run_realtime
        run_realtime()
    elif choice == "2":
        from src.collect_data import add_new_sign_wizard
        add_new_sign_wizard()
    elif choice == "3":
        from src.collect_data import collect_samples
        collect_samples(auto_retrain=True)
    elif choice == "4":
        generate_dataset()
        train_and_evaluate()
    elif choice == "5":
        run_offline_verification()
    elif choice == "0":
        sys.exit(0)
    else:
        print(f"Invalid option: {choice}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangla Sign Language Recognition Launcher")
    parser.add_argument(
        "--mode",
        choices=["predict", "add", "collect", "train", "test", "menu"],
        default="predict",
        help="Execution mode (default: real-time webcam recognition)",
    )
    parser.add_argument("--camera", type=int, default=None, help="Webcam index (default: auto-detect)")
    args = parser.parse_args()

    if args.mode == "predict":
        from src.realtime_predict import run_realtime
        run_realtime(camera_index=args.camera)
    elif args.mode == "add":
        from src.collect_data import add_new_sign_wizard
        add_new_sign_wizard(camera_index=args.camera)
    elif args.mode == "collect":
        from src.collect_data import collect_samples
        collect_samples(camera_index=args.camera, auto_retrain=True)
    elif args.mode == "train":
        generate_dataset()
        train_and_evaluate()
    elif args.mode == "test":
        run_offline_verification()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
