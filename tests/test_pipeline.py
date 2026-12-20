"""Automated tests for BdSL feature invariance, dataset, model, and Bangla HUD."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.bangla_ui import BanglaHUD
from src.config import BDSL_CLASSES
from src.features import NUM_FEATURES, extract_features
from src.generate_bootstrap_data import _synthesize_pose, generate_dataset
from src.hand_tracker import HandTracker
from src.speech import BanglaSpeaker
from src.train_model import train_and_evaluate


class TestBdSLPipeline(unittest.TestCase):
    """Verify core mathematical invariances, training, and UI rendering."""

    def test_feature_translation_and_scale_invariance(self) -> None:
        rng = np.random.default_rng(7)
        pts = _synthesize_pose("5_pach", rng)
        base_feat = extract_features(pts)
        self.assertEqual(base_feat.shape, (NUM_FEATURES,))
        self.assertFalse(np.isnan(base_feat).any())

        # Translation invariance
        shifted = pts + np.array([0.42, -0.31, 0.15], dtype=np.float32)
        shifted_feat = extract_features(shifted)
        np.testing.assert_allclose(base_feat, shifted_feat, atol=1e-4)

        # Scale invariance
        scaled = (pts - pts[0]) * 2.75 + pts[0]
        scaled_feat = extract_features(scaled)
        np.testing.assert_allclose(base_feat, scaled_feat, atol=1e-4)

    def test_bangla_hud_renders_without_error(self) -> None:
        hud = BanglaHUD()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        out = hud.draw_prediction_hud(
            frame=frame,
            predicted_bangla="০ (শূন্য)",
            confidence=0.94,
            top3=[("০ (শূন্য)", 0.94), ("৫ (পাঁচ)", 0.04), ("৪ (চার)", 0.02)],
            sentence_tokens=["০", "ভালো"],
            hold_progress=0.5,
            fps=30.0,
            hand_detected=True,
            status_note="Test",
            camera_blank=True,
            camera_index=0,
            auto_speak=True,
            toast_message="Speaking Bangla...",
        )
        hud.draw_hand_badge(out, (100, 180, 320, 420), "Left: ৪ (চার) (88%)", confident=True)
        self.assertEqual(out.shape, (720, 1280, 3))
        self.assertGreater(int(out.sum()), 0)

    def test_bangla_speaker_formats_tokens(self) -> None:
        spoken = BanglaSpeaker.format_spoken_text(["০", "৫", "ভালো", "না"])
        self.assertEqual(spoken, "শূন্য পাঁচ ভালো না")

    def test_hand_tracker_initializes(self) -> None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandTracker(max_num_hands=2) as tracker:
            hands = tracker.detect(blank)
            self.assertEqual(hands, [])

    def test_dataset_and_training_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "test_bdsl.csv"
            results_dir = Path(tmpdir) / "results"
            df = generate_dataset(samples_per_class=40, output_csv=csv_path, seed=11)
            self.assertEqual(len(df), 40 * len(BDSL_CLASSES))
            metrics = train_and_evaluate(
                dataset_path=csv_path,
                models_dir=Path(tmpdir) / "models",
                results_dir=results_dir,
                random_state=11,
            )
            self.assertGreaterEqual(metrics["benchmark"][0]["test_accuracy"], 0.85)
            self.assertTrue((results_dir / "confusion_matrix.png").exists())
            self.assertTrue((results_dir / "model_comparison.png").exists())
            self.assertTrue((results_dir / "feature_importance.png").exists())
            self.assertTrue((results_dir / "PROJECT_EVALUATION_REPORT.md").exists())


if __name__ == "__main__":
    unittest.main()
