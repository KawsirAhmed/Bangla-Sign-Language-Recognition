# Real-Time Bangla Sign Language (BdSL) Recognition

A real-time computer vision and machine learning system for recognizing **Bangla Sign Language (বাংলা ইশারা ভাষা)** gestures from a live webcam feed using **MediaPipe 21-point Hand Landmarks**, **68-dimensional 2D geometric feature engineering**, and **Scikit-Learn classifiers** with crisp **Bangla Unicode HUD rendering**.

## Features
- **Real-Time Multi-Hand Recognition** via OpenCV + MediaPipe 21-point Hand Landmarks (`max_num_hands=2` with independent Left/Right smoothing and per-hand badges).
- **Bangla Unicode Display** using macOS CoreText / Pillow — renders real Bangla text (`০ (শূন্য)`, `ভালো`, `না`) instead of `???`.
- **15 Distinct BdSL Classes**: Bangla numerals `০–৯` (`শূন্য` to `নয়`) + 5 everyday signs: `ভালো (Good)`, `না / বন্ধ (No/Stop)`, `খারাপ (Bad)`, `অল্প (Little)`, and `সাহায্য (Help)` — plus `--mode add` to teach any custom Bangla word/letter in 10 seconds.
- **Live Bangla Sentence Builder + Sign-to-Speech (TTS)**: Hold a sign steady (~0.7s) or press `SPACE` to append words/digits, and press `S` (or toggle `A` for Auto-Speak) to hear offline Bangla voice output via macOS native `Piya` voice.
- **Temporal Probability Smoothing**: Averages predicted class probabilities across the last 10 frames to remove jitter.
- **4-Model Benchmarking & Senior Project Report**: Automatically compares **Random Forest**, **SVM (RBF)**, **MLP Neural Network**, and **KNN** with 5-Fold Stratified CV and exports `confusion_matrix.png`, `model_comparison.png`, `feature_importance.png` (XAI), and `PROJECT_EVALUATION_REPORT.md` in `results/`.
- **Snapshot & Transcript Logger**: Press `P` anytime to save an annotated screenshot + timestamped Bangla transcript in `results/snapshots/`.
- **100% Offline & Private**: Runs completely locally (MediaPipe TFLite + Scikit-Learn + CoreText + macOS `say`) — requires no API keys, cloud accounts, or internet connection.
- **Interactive Webcam Data Collector**: Record your own real webcam samples or custom Bangla signs anytime.

## Project Structure
```text
bangla-sign-language-recognition/
├── main.py                         # Unified launcher (Run this in VS Code!)
├── requirements.txt
├── .vscode/
│   ├── settings.json               # Auto-selects .venv Python 3.12
│   └── launch.json                 # One-click VS Code Run/Debug configs
├── src/
│   ├── config.py                   # Paths, 12 BdSL classes, thresholds
│   ├── features.py                 # 68 geometric + normalized 2D landmark features
│   ├── camera_utils.py             # Auto non-blank camera detection & hot-switch
│   ├── hand_tracker.py             # MediaPipe hand detection & skeleton overlay
│   ├── bangla_ui.py                # CoreText/Pillow Bangla Unicode HUD renderer
│   ├── speech.py                   # Offline Bangla Sign-to-Speech (TTS) engine
│   ├── generate_bootstrap_data.py  # 3D kinematic hand-pose dataset generator
│   ├── train_model.py              # RF / SVM / MLP training & XAI plot generation
│   ├── collect_data.py             # Interactive webcam data recorder
│   └── realtime_predict.py         # Real-time recognizer & sentence builder
├── data/
│   └── bdsl_landmarks.csv          # Extracted 68-feature landmark dataset
├── models/
│   ├── bdsl_model.pkl              # Best trained classifier pipeline
│   ├── labels.json                 # Class metadata
│   └── metrics.json                # Evaluation metrics & classification report
└── results/
    ├── confusion_matrix.png        # Confusion matrix heatmap
    ├── model_comparison.png        # Classifier accuracy/F1 comparison chart
    ├── feature_importance.png      # Top-15 geometric features (XAI)
    └── snapshots/                  # Saved webcam screenshots & transcript.txt
```

## Quick Start in VS Code
1. Open the folder `B-Sign AI` in VS Code (`File -> Open Folder...`).
2. Open `main.py` and click the **Run Python File** (`▶`) button at the top-right (or press `F5`) to launch **Real-Time Webcam Recognition** directly.

### Direct Terminal Commands
```bash
# Activate virtual environment
source .venv/bin/activate

# 1. Run Real-Time Webcam Recognition
python main.py --mode predict

# 2. Collect Custom Webcam Samples
python main.py --mode collect

# 3. Train & Benchmark Models + Save Confusion Matrix
python main.py --mode train

# 4. Run Offline Verification (No Webcam Needed)
python main.py --mode test
```

## Real-Time Webcam Controls
| Key | Action |
|---|---|
| `SPACE` | Immediately add current Bangla sign to output bar |
| `S` | Speak output sentence (or current sign) in Bangla voice |
| `A` | Toggle Auto-Speak ON/OFF when signs are added |
| `P` | Save annotated snapshot PNG + Bangla transcript |
| `B` | Undo / remove last token |
| `C` | Clear output sentence |
| `G` | Toggle on-screen Sign Guide cheat-sheet |
| `V` | Switch webcam (e.g. skip virtual cameras) |
| `Q` / `ESC` | Quit |
