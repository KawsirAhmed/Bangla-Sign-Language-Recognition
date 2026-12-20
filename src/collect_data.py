"""Interactive webcam data collector for Bangla Sign Language (BdSL) landmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd

from src.bangla_ui import BanglaHUD
from src.camera_utils import open_working_camera, switch_next_camera
from src.config import BDSL_CLASSES, DATA_DIR, DATASET_CSV, LABELS_JSON, MODELS_DIR
from src.features import extract_features, get_feature_names
from src.hand_tracker import HandTracker
from src.train_model import train_and_evaluate


def _save_custom_label_meta(
    key: str,
    bangla_text: str,
    english_text: str,
    guide_text: str,
) -> None:
    """Persist custom Bangla class metadata into models/labels.json."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if LABELS_JSON.exists():
        try:
            with open(LABELS_JSON, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

    existing[key] = {
        "key": key,
        "bangla": f"{bangla_text} ({english_text})" if english_text and english_text != bangla_text else bangla_text,
        "token": bangla_text,
        "english": english_text or bangla_text,
        "guide": guide_text,
        
    }

    with open(LABELS_JSON, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def collect_samples(
    target_per_class: int = 120,
    camera_index: int | None = None,
    custom_key: str | None = None,
    custom_bangla: str | None = None,
    custom_english: str | None = None,
    custom_guide: str = "Custom Bangla sign",
    replace_bootstrap: bool = False,
    auto_retrain: bool = False,
) -> None:
    """Open webcam and interactively record 68-feature landmark samples."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    feature_cols = get_feature_names()

    classes = list(BDSL_CLASSES)
    if custom_key:
        bangla_val = custom_bangla or custom_key
        english_val = custom_english or bangla_val
        _save_custom_label_meta(custom_key, bangla_val, english_val, custom_guide)
        classes.insert(
            0,
            {
                "id": len(classes),
                "key": custom_key,
                "bangla": f"{bangla_val} ({english_val})" if english_val != bangla_val else bangla_val,
                "token": bangla_val,
                "english": english_val,
                "guide": custom_guide,
            },
        )

    existing_df = pd.read_csv(DATASET_CSV) if DATASET_CSV.exists() else pd.DataFrame()
    new_rows: list[dict] = []
    recorded_counts: dict[str, int] = {}

    cap, active_cam_idx = open_working_camera(preferred_index=camera_index)

    hud = BanglaHUD()
    class_idx = 0
    is_recording = False

    print("\n=== BdSL Interactive Data Collector ===")
    print("Controls: [R] Record/Pause | [N] Next Class | [P] Prev Class | [Q] Save & Quit")

    try:
        with HandTracker(max_num_hands=1) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)

                current_cls = classes[class_idx]
                cls_key = current_cls["key"]
                hands = tracker.detect(frame)

                if hands:
                    hand = hands[0]
                    tracker.draw_hand(frame, hand)
                    if is_recording:
                        feats = extract_features(hand.landmarks)
                        row = {col: float(val) for col, val in zip(feature_cols, feats)}
                        row["label"] = cls_key
                        row["source"] = "webcam"
                        new_rows.append(row)
                        recorded_counts[cls_key] = recorded_counts.get(cls_key, 0) + 1
                        if recorded_counts[cls_key] >= target_per_class:
                            is_recording = False

                display = hud.draw_collector_hud(
                    frame=frame,
                    class_bangla=current_cls["bangla"],
                    class_guide=current_cls["guide"],
                    sample_count=recorded_counts.get(cls_key, 0),
                    target_count=target_per_class,
                    is_recording=is_recording,
                    hand_detected=bool(hands),
                    camera_index=active_cam_idx,
                )
                cv2.imshow("BdSL Data Collector", display)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("r"):
                    is_recording = not is_recording
                elif key == ord("n"):
                    is_recording = False
                    class_idx = (class_idx + 1) % len(classes)
                elif key == ord("p"):
                    is_recording = False
                    class_idx = (class_idx - 1) % len(classes)
                elif key == ord("v"):
                    is_recording = False
                    cap, active_cam_idx = switch_next_camera(cap, active_cam_idx)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not new_rows:
        print("[INFO] No new samples recorded. Dataset unchanged.")
        return

    new_df = pd.DataFrame(new_rows)
    if not existing_df.empty:
        if replace_bootstrap:
            collected_labels = set(new_df["label"].unique())
            mask = ~(
                existing_df["label"].isin(collected_labels)
                & (existing_df.get("source", "bootstrap") == "bootstrap")
            )
            existing_df = existing_df[mask]
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(DATASET_CSV, index=False)
    print(f"[OK] Added {len(new_df)} webcam samples -> {DATASET_CSV}")
    if auto_retrain:
        print("[INFO] Retraining BdSL model with your new custom sign...")
        train_and_evaluate()
    else:
        print("[TIP] Now run `python3 main.py --mode train` to retrain with your new samples!")


def add_new_sign_wizard(camera_index: int | None = None) -> None:
    """Interactive terminal wizard to teach the AI any new Bangla word/letter."""
    print("\n============================================================")
    print("   Add New Custom Bangla Sign (নতুন বাংলা সাইন যোগ করুন)")
    print("============================================================")
    bangla_word = input("Bangla word/letter likhun (e.g. হ্যালো / ধন্যবাদ / অ): ").strip()
    if not bangla_word:
        print("[INFO] Cancelled — no Bangla label entered.")
        return
    english_word = input("English meaning (optional, e.g. Hello): ").strip() or bangla_word
    safe_key = f"custom_{english_word.lower().replace(' ', '_')}"

    print(f"\n[READY] Camera khulche '{bangla_word}' record korar jonno!")
    print("  1) Camera-r shamne tomar hat-er sign-ta dekhao")
    print("  2) [R] press kore ~100 sample record koro (4-5 seconds)")
    print("  3) [Q] press korlei auto-train hoye ready hoye jabe!\n")

    collect_samples(
        target_per_class=120,
        camera_index=camera_index,
        custom_key=safe_key,
        custom_bangla=bangla_word,
        custom_english=english_word,
        custom_guide=f"Show your hand sign for '{bangla_word}' and press R",
        auto_retrain=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect webcam BdSL hand landmark data.")
    parser.add_argument("--target", type=int, default=120, help="Samples per class")
    parser.add_argument("--camera", type=int, default=None, help="Webcam index (default: auto-detect)")
    parser.add_argument("--custom-label", type=str, default=None, help="Add a custom Bangla/ASCII class")
    parser.add_argument("--replace-bootstrap", action="store_true", help="Replace synthetic samples for recorded classes")
    args = parser.parse_args()
    collect_samples(
        target_per_class=args.target,
        camera_index=args.camera,
        custom_key=args.custom_label,
        replace_bootstrap=args.replace_bootstrap,
    )


if __name__ == "__main__":
    main()
