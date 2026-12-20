"""Real-time webcam Bangla Sign Language (BdSL) recognition and sentence builder."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import time

import cv2
import joblib
import numpy as np

from src.bangla_ui import BanglaHUD
from src.camera_utils import open_working_camera, switch_next_camera
from src.config import (
    BDSL_CLASSES,
    CONFIDENCE_THRESHOLD,
    HOLD_FRAMES_TO_COMMIT,
    MODEL_PATH,
    SMOOTHING_WINDOW,
    SNAPSHOTS_DIR,
)
from src.features import extract_features
from src.hand_tracker import HandTracker
from src.speech import BanglaSpeaker
from src.train_model import train_and_evaluate


def _draw_gesture_guide_overlay(frame: np.ndarray, page: int = 0) -> None:
    """Draw a paged reference cheat-sheet (10 classes per page)."""
    h, _ = frame.shape[:2]
    panel_w = 460
    panel_h = min(h - 135, 320)
    overlay = frame[115:115 + panel_h, 16:16 + panel_w].copy()
    cv2.rectangle(frame, (16, 115), (16 + panel_w, 115 + panel_h), (15, 23, 42), -1)
    cv2.addWeighted(
        frame[115:115 + panel_h, 16:16 + panel_w], 0.82,
        overlay, 0.18, 0,
        frame[115:115 + panel_h, 16:16 + panel_w],
    )
    per_page = 10
    total_pages = (len(BDSL_CLASSES) + per_page - 1) // per_page
    page = page % total_pages
    start = page * per_page
    end = min(start + per_page, len(BDSL_CLASSES))

    cv2.putText(
        frame,
        f"Sign Guide - Page {page + 1}/{total_pages} ({len(BDSL_CLASSES)} classes) [G] next:",
        (28, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (56, 189, 248), 2,
    )
    for i, item in enumerate(BDSL_CLASSES[start:end]):
        y = 164 + i * 23
        if y > 106 + panel_h:
            break
        line = f"{item['english']:8s}: {item['guide'][:44]}"
        cv2.putText(
            frame, line, (28, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1,
        )


def run_realtime(camera_index: int | None = None) -> None:
    """Launch real-time webcam Bangla Sign Language recognizer."""
    if not MODEL_PATH.exists():
        print("[INFO] Trained model not found. Training initial BdSL model first...")
        train_and_evaluate()

    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    label_encoder = artifact["label_encoder"]
    class_meta = artifact["class_meta"]
    model_name = artifact.get("model_name", "BdSL")
    test_acc = artifact.get("test_accuracy", 0.0)

    cap, active_cam_idx = open_working_camera(preferred_index=camera_index)

    hud = BanglaHUD()
    speaker = BanglaSpeaker()
    prob_buffers: dict[str, deque[np.ndarray]] = {
        "Left": deque(maxlen=SMOOTHING_WINDOW),
        "Right": deque(maxlen=SMOOTHING_WINDOW),
    }
    sentence_tokens: list[str] = []

    stable_key: str | None = None
    stable_frames = 0
    committed_current_hold = False
    last_committed_token: str | None = None
    last_commit_time = 0.0
    show_guide = False
    guide_page = 0  
    auto_speak = False
    toast_message = ""
    toast_until = 0.0

    prev_time = time.perf_counter()
    fps = 0.0

    print("\n=== Real-Time Bangla Sign Language Recognition Started ===")
    print(f"Loaded model: {model_name} (Test Acc: {test_acc * 100:.2f}%) | Camera #{active_cam_idx}")
    print("Controls: [SPACE] Add | [S] Speak Bangla | [A] Auto-Speak | [P] Snapshot | [G] Guide | [V] Cam | [Q] Quit")

    try:
        with HandTracker(max_num_hands=2) as tracker:
            while True:
                t_frame_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                hands = tracker.detect(frame)

                predicted_bangla = ""
                current_token = ""
                confidence = 0.0
                top3: list[tuple[str, float]] = []

                if hands:
                    active_sides: set[str] = set()
                    best_hand_result = None

                    for idx, hand in enumerate(hands):
                        side_key = hand.handedness if hand.handedness not in active_sides else f"{hand.handedness}_{idx}"
                        active_sides.add(side_key)
                        if side_key not in prob_buffers:
                            prob_buffers[side_key] = deque(maxlen=SMOOTHING_WINDOW)

                        features = extract_features(hand.landmarks).reshape(1, -1)
                        probs = pipeline.predict_proba(features)[0]
                        prob_buffers[side_key].append(probs)
                        avg_probs = np.mean(prob_buffers[side_key], axis=0)

                        sorted_idx = np.argsort(avg_probs)[::-1]
                        top_idx = int(sorted_idx[0])
                        hand_conf = float(avg_probs[top_idx])
                        hand_key = str(label_encoder.inverse_transform([top_idx])[0])
                        hand_meta = class_meta.get(hand_key, {})
                        hand_bangla = hand_meta.get("bangla", hand_key)
                        hand_token = hand_meta.get("token", hand_key)

                        hand_top3 = []
                        for i_cls in sorted_idx[:3]:
                            k = str(label_encoder.inverse_transform([int(i_cls)])[0])
                            m = class_meta.get(k, {})
                            hand_top3.append((m.get("bangla", k), float(avg_probs[int(i_cls)])))

                        is_conf = hand_conf >= CONFIDENCE_THRESHOLD
                        line_color = (80, 220, 140) if is_conf else (251, 191, 36)
                        tracker.draw_hand(frame, hand, color_line=line_color)

                        badge_lbl = hand_bangla if is_conf else "অস্পষ্ট"
                        hud.draw_hand_badge(
                            frame,
                            hand.bbox,
                            f"{hand.handedness}: {badge_lbl} ({hand_conf * 100:.0f}%)",
                            confident=is_conf,
                        )

                        if best_hand_result is None or hand_conf > best_hand_result[0]:
                            best_hand_result = (
                                hand_conf,
                                hand_key,
                                hand_bangla,
                                hand_token,
                                hand_top3,
                            )

                    # Clear smoothing buffers for hands no longer in frame
                    for key_buf in list(prob_buffers.keys()):
                        if key_buf not in active_sides:
                            prob_buffers[key_buf].clear()

                    assert best_hand_result is not None
                    confidence, top_key, top_bangla, top_token, top3 = best_hand_result

                    if confidence >= CONFIDENCE_THRESHOLD:
                        predicted_bangla = top_bangla
                        current_token = top_token

                        if top_key == stable_key:
                            stable_frames += 1
                        else:
                            stable_key = top_key
                            stable_frames = 1
                            committed_current_hold = False

                        now_commit = time.perf_counter()
                        can_repeat = (
                            current_token != last_committed_token
                            or (now_commit - last_commit_time) >= 2.5
                        )
                        if (
                            stable_frames >= HOLD_FRAMES_TO_COMMIT
                            and not committed_current_hold
                            and can_repeat
                        ):
                            sentence_tokens.append(current_token)
                            committed_current_hold = True
                            last_committed_token = current_token
                            last_commit_time = now_commit
                            if auto_speak:
                                speaker.speak([current_token])
                    else:
                        predicted_bangla = "অস্পষ্ট (Uncertain)"
                        stable_key = None
                        stable_frames = 0
                        committed_current_hold = False
                else:
                    for buf in prob_buffers.values():
                        buf.clear()
                    stable_key = None
                    stable_frames = 0
                    committed_current_hold = False

                now = time.perf_counter()
                dt = max(now - prev_time, 1e-6)
                fps = 0.85 * fps + 0.15 * (1.0 / dt)
                latency_ms = (now - t_frame_start) * 1000.0
                prev_time = now

                hold_progress = (
                    0.0
                    if committed_current_hold
                    else min(1.0, stable_frames / float(HOLD_FRAMES_TO_COMMIT))
                )

                if show_guide:
                    _draw_gesture_guide_overlay(frame,guide_page)

                active_toast = toast_message if time.perf_counter() < toast_until else ""

                display = hud.draw_prediction_hud(
                    frame=frame,
                    predicted_bangla=predicted_bangla,
                    confidence=confidence,
                    top3=top3,
                    sentence_tokens=sentence_tokens,
                    hold_progress=hold_progress,
                    fps=fps,
                    hand_detected=bool(hands),
                    status_note=f"{model_name} | {latency_ms:.0f}ms | {len(hands)}/2 hands",
                    camera_blank=bool(frame.std() < 1.5),
                    camera_index=active_cam_idx,
                    auto_speak=auto_speak,
                    toast_message=active_toast,
                )
                cv2.imshow("Bangla Sign Language Recognition (Real-Time)", display)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" ") and current_token:
                    sentence_tokens.append(current_token)
                    if auto_speak:
                        speaker.speak([current_token])
                elif key == ord("s"):
                    to_say = sentence_tokens if sentence_tokens else ([current_token] if current_token else [])
                    if speaker.speak(to_say):
                        toast_message = "Speaking Bangla..."
                        toast_until = time.perf_counter() + 2.0
                elif key == ord("a"):
                    auto_speak = not auto_speak
                    toast_message = f"Auto-Speak: {'ON' if auto_speak else 'OFF'}"
                    toast_until = time.perf_counter() + 2.0
                elif key == ord("p"):
                    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap_path = SNAPSHOTS_DIR / f"bdsl_{stamp}.png"
                    cv2.imwrite(str(snap_path), display)
                    with open(SNAPSHOTS_DIR / "transcript.txt", "a", encoding="utf-8") as tf:
                        line = " ".join(sentence_tokens) if sentence_tokens else (predicted_bangla or "No sign")
                        tf.write(f"[{stamp}] {line}\n")
                    toast_message = f"Saved: {snap_path.name}"
                    toast_until = time.perf_counter() + 2.2
                elif key == ord("b") and sentence_tokens:
                    sentence_tokens.pop()
                elif key == ord("c"):
                    sentence_tokens.clear()
                    last_committed_token = None
                elif key == ord("g"):
                    if not show_guide:
                        show_guide = True
                        guide_page = 0
                    else:
                        guide_page += 1
                        if guide_page >= (len(BDSL_CLASSES) + 9) // 10:
                            show_guide = False
                            guide_page = 0
                elif key == ord("v"):
                    cap, active_cam_idx = switch_next_camera(cap, active_cam_idx)
                    for buf in prob_buffers.values():
                        buf.clear()
    finally:
        speaker.stop()
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time BdSL webcam recognizer.")
    parser.add_argument("--camera", type=int, default=None, help="Webcam device index (default: auto-detect)")
    args = parser.parse_args()
    run_realtime(camera_index=args.camera)


if __name__ == "__main__":
    main()
