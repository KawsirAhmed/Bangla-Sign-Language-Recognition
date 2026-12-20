"""Train, benchmark, and evaluate ML classifiers for Bangla Sign Language (BdSL)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

if not os.environ.get("MPLCONFIGDIR"):
    _mpl_home = Path.home() / ".matplotlib"
    if not os.access(_mpl_home.parent, os.W_OK):
        os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "bdsl_matplotlib")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from src.config import (
    BDSL_CLASSES,
    CLASS_BY_KEY,
    DATASET_CSV,
    LABELS_JSON,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RESULTS_DIR,
)
from src.features import get_feature_names
from src.generate_bootstrap_data import generate_dataset


def _build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Create candidate sklearn pipelines for fair comparison."""
    return {
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=220,
                max_depth=18,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                SVC(
                    C=6.0,
                    gamma="scale",
                    kernel="rbf",
                    random_state=random_state,
                ),
                cv=3,
                ensemble=False,
            )),
        ]),
        "MLP_NeuralNet": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                max_iter=350,
                early_stopping=True,
                random_state=random_state,
            )),
        ]),
        "KNN_Distance": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                metric="euclidean",
            )),
        ]),
    }


def _save_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Save a publication-ready confusion matrix heatmap."""
    display_names = [
        CLASS_BY_KEY[k]["english"] if k in CLASS_BY_KEY else k for k in labels
    ]
    fig, ax = plt.subplots(figsize=(10, 8), dpi=140)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
        ax=ax,
    )
    ax.set_title(f"BdSL Recognition Confusion Matrix ({model_name})", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_evaluation_report(
    benchmark_rows: list[dict],
    report: dict,
    class_names: list[str],
    class_meta: dict[str, dict],
    best_name: str,
    num_samples: int,
    num_features: int,
    out_path: Path,
) -> None:
    """Save a Markdown evaluation report ready for Senior Project / Thesis documentation."""
    lines = [
        "# Bangla Sign Language (BdSL) Recognition — Evaluation Report",
        "",
        "## 1. Dataset & Feature Summary",
        f"- **Total Samples:** {num_samples}",
        f"- **Total Sign Classes:** {len(class_names)}",
        f"- **Engineered Features:** {num_features} (2D translation/scale-invariant landmarks, tip distances, tip-PIP/MCP ratios, joint flexion cosines, inter-tip distances, thumb-across-palm ratios)",
        f"- **Selected Best Classifier:** `{best_name}`",
        "",
        "## 2. Multi-Model Benchmark (5-Fold Stratified CV & 20% Hold-Out Test)",
        "| Model | 5-Fold CV Accuracy | Test Accuracy | Macro F1-Score |",
        "|---|---:|---:|---:|",
    ]
    for row in benchmark_rows:
        lines.append(
            f"| {row['model']} | {row['cv_accuracy']:.4f} | {row['test_accuracy']:.4f} | {row['macro_f1']:.4f} |"
        )
    lines.extend([
        "",
        f"## 3. Per-Class Test Performance (`{best_name}`)",
        "| Class | Bangla Label | Precision | Recall | F1-Score | Support |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for key in class_names:
        if key in report:
            m = report[key]
            bn = class_meta.get(key, {}).get("bangla", key)
            lines.append(
                f"| `{key}` | {bn} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |"
            )
    lines.extend([
        "",
        "## 4. Visual Artifacts",
        "- `results/confusion_matrix.png`",
        "- `results/model_comparison.png`",
        "- `results/feature_importance.png`",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _save_feature_importance(
    pipeline: Pipeline,
    feature_names: list[str],
    out_path: Path,
    top_k: int = 15,
) -> None:
    """Save horizontal bar chart of Top-K most important engineered features."""
    clf = pipeline.named_steps.get("clf")
    if clf is None or not hasattr(clf, "feature_importances_"):
        return
    importances = np.asarray(clf.feature_importances_, dtype=np.float32)
    top_idx = np.argsort(importances)[-top_k:]
    names = [feature_names[i] for i in top_idx]
    vals = importances[top_idx]

    fig, ax = plt.subplots(figsize=(9, 6), dpi=140)
    ax.barh(names, vals, color="#0ea5e9")
    ax.set_title(f"Top-{top_k} Most Important Geometric Features (XAI)", fontsize=13)
    ax.set_xlabel("Relative Importance")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_evaluation_report(
    benchmark_rows: list[dict],
    report: dict,
    class_names: list[str],
    class_meta: dict[str, dict],
    best_name: str,
    num_samples: int,
    num_features: int,
    out_path: Path,
) -> None:
    """Save a Markdown evaluation report ready for Senior Project / Thesis documentation."""
    lines = [
        "# Bangla Sign Language (BdSL) Recognition — Evaluation Report",
        "",
        "## 1. Dataset & Feature Summary",
        f"- **Total Samples:** {num_samples}",
        f"- **Total Sign Classes:** {len(class_names)}",
        f"- **Engineered Features:** {num_features} (2D translation/scale-invariant landmarks, tip distances, tip-PIP/MCP ratios, joint flexion cosines, inter-tip distances, thumb-across-palm ratios)",
        f"- **Selected Best Classifier:** `{best_name}`",
        "",
        "## 2. Multi-Model Benchmark (5-Fold Stratified CV & 20% Hold-Out Test)",
        "| Model | 5-Fold CV Accuracy | Test Accuracy | Macro F1-Score |",
        "|---|---:|---:|---:|",
    ]
    for row in benchmark_rows:
        lines.append(
            f"| {row['model']} | {row['cv_accuracy']:.4f} | {row['test_accuracy']:.4f} | {row['macro_f1']:.4f} |"
        )
    lines.extend([
        "",
        f"## 3. Per-Class Test Performance (`{best_name}`)",
        "| Class | Bangla Label | Precision | Recall | F1-Score | Support |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for key in class_names:
        if key in report:
            m = report[key]
            bn = class_meta.get(key, {}).get("bangla", key)
            lines.append(
                f"| `{key}` | {bn} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |"
            )
    lines.extend([
        "",
        "## 4. Visual Artifacts",
        "- `results/confusion_matrix.png`",
        "- `results/model_comparison.png`",
        "- `results/feature_importance.png`",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _save_model_comparison(results: list[dict], out_path: Path) -> None:
    """Save bar chart comparing accuracy and macro-F1 across models."""
    df_res = pd.DataFrame(results).melt(
        id_vars="model",
        value_vars=["cv_accuracy", "test_accuracy", "macro_f1"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    sns.barplot(data=df_res, x="model", y="score", hue="metric", ax=ax, palette="viridis")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Classifier Benchmark Comparison on BdSL Landmarks", fontsize=13)
    ax.set_ylabel("Score (0 - 1)")
    ax.set_xlabel("Model")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_evaluation_report(
    benchmark_rows: list[dict],
    report: dict,
    class_names: list[str],
    class_meta: dict[str, dict],
    best_name: str,
    num_samples: int,
    num_features: int,
    out_path: Path,
) -> None:
    """Save a Markdown evaluation report ready for Senior Project / Thesis documentation."""
    lines = [
        "# Bangla Sign Language (BdSL) Recognition — Evaluation Report",
        "",
        "## 1. Dataset & Feature Summary",
        f"- **Total Samples:** {num_samples}",
        f"- **Total Sign Classes:** {len(class_names)}",
        f"- **Engineered Features:** {num_features} (2D translation/scale-invariant landmarks, tip distances, tip-PIP/MCP ratios, joint flexion cosines, inter-tip distances, thumb-across-palm ratios)",
        f"- **Selected Best Classifier:** `{best_name}`",
        "",
        "## 2. Multi-Model Benchmark (5-Fold Stratified CV & 20% Hold-Out Test)",
        "| Model | 5-Fold CV Accuracy | Test Accuracy | Macro F1-Score |",
        "|---|---:|---:|---:|",
    ]
    for row in benchmark_rows:
        lines.append(
            f"| {row['model']} | {row['cv_accuracy']:.4f} | {row['test_accuracy']:.4f} | {row['macro_f1']:.4f} |"
        )
    lines.extend([
        "",
        f"## 3. Per-Class Test Performance (`{best_name}`)",
        "| Class | Bangla Label | Precision | Recall | F1-Score | Support |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for key in class_names:
        if key in report:
            m = report[key]
            bn = class_meta.get(key, {}).get("bangla", key)
            lines.append(
                f"| `{key}` | {bn} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |"
            )
    lines.extend([
        "",
        "## 4. Visual Artifacts",
        "- `results/confusion_matrix.png`",
        "- `results/model_comparison.png`",
        "- `results/feature_importance.png`",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _save_feature_importance(
    pipeline: Pipeline,
    feature_names: list[str],
    out_path: Path,
    top_k: int = 15,
) -> None:
    """Save horizontal bar chart of Top-K most important engineered features."""
    clf = pipeline.named_steps.get("clf")
    if clf is None or not hasattr(clf, "feature_importances_"):
        return
    importances = np.asarray(clf.feature_importances_, dtype=np.float32)
    top_idx = np.argsort(importances)[-top_k:]
    names = [feature_names[i] for i in top_idx]
    vals = importances[top_idx]

    fig, ax = plt.subplots(figsize=(9, 6), dpi=140)
    ax.barh(names, vals, color="#0ea5e9")
    ax.set_title(f"Top-{top_k} Most Important Geometric Features (XAI)", fontsize=13)
    ax.set_xlabel("Relative Importance")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_evaluation_report(
    benchmark_rows: list[dict],
    report: dict,
    class_names: list[str],
    class_meta: dict[str, dict],
    best_name: str,
    num_samples: int,
    num_features: int,
    out_path: Path,
) -> None:
    """Save a Markdown evaluation report ready for Senior Project / Thesis documentation."""
    lines = [
        "# Bangla Sign Language (BdSL) Recognition — Evaluation Report",
        "",
        "## 1. Dataset & Feature Summary",
        f"- **Total Samples:** {num_samples}",
        f"- **Total Sign Classes:** {len(class_names)}",
        f"- **Engineered Features:** {num_features} (2D translation/scale-invariant landmarks, tip distances, tip-PIP/MCP ratios, joint flexion cosines, inter-tip distances, thumb-across-palm ratios)",
        f"- **Selected Best Classifier:** `{best_name}`",
        "",
        "## 2. Multi-Model Benchmark (5-Fold Stratified CV & 20% Hold-Out Test)",
        "| Model | 5-Fold CV Accuracy | Test Accuracy | Macro F1-Score |",
        "|---|---:|---:|---:|",
    ]
    for row in benchmark_rows:
        lines.append(
            f"| {row['model']} | {row['cv_accuracy']:.4f} | {row['test_accuracy']:.4f} | {row['macro_f1']:.4f} |"
        )
    lines.extend([
        "",
        f"## 3. Per-Class Test Performance (`{best_name}`)",
        "| Class | Bangla Label | Precision | Recall | F1-Score | Support |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for key in class_names:
        if key in report:
            m = report[key]
            bn = class_meta.get(key, {}).get("bangla", key)
            lines.append(
                f"| `{key}` | {bn} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |"
            )
    lines.extend([
        "",
        "## 4. Visual Artifacts",
        "- `results/confusion_matrix.png`",
        "- `results/model_comparison.png`",
        "- `results/feature_importance.png`",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate(
    dataset_path: Path = DATASET_CSV,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Load dataset, benchmark 3 classifiers, export best model + plots."""
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / MODEL_PATH.name
    labels_json = models_dir / LABELS_JSON.name
    metrics_path = models_dir / METRICS_PATH.name

    if not dataset_path.exists():
        print(f"[INFO] Dataset not found at {dataset_path}. Generating bootstrap dataset...")
        generate_dataset(samples_per_class=350, output_csv=dataset_path, seed=random_state)

    df = pd.read_csv(dataset_path)
    feature_cols = get_feature_names()
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing expected feature columns: {missing[:5]}")

    X = df[feature_cols].values.astype(np.float32)
    y_raw = df["label"].astype(str).values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = list(label_encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    candidates = _build_candidate_models(random_state=random_state)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    benchmark_rows: list[dict] = []
    best_name = ""
    best_score = -1.0
    best_pipeline = None
    best_pred = None

    print("\n=== Training & Benchmarking BdSL Classifiers ===")
    for name, pipeline in candidates.items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="accuracy")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        test_acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        cv_mean = float(np.mean(cv_scores))

        print(
            f"  {name:15s} | 5-Fold CV Acc: {cv_mean:.4f} | "
            f"Test Acc: {test_acc:.4f} | Macro-F1: {macro_f1:.4f}"
        )

        benchmark_rows.append({
            "model": name,
            "cv_accuracy": round(cv_mean, 4),
            "test_accuracy": round(test_acc, 4),
            "macro_f1": round(macro_f1, 4),
        })

        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = name
            best_pipeline = pipeline
            best_pred = y_pred

    assert best_pipeline is not None and best_pred is not None

    # Refit best model on full dataset? Better: keep test metrics honest, and save model
    cm = confusion_matrix(y_test, best_pred)
    report = classification_report(
        y_test, best_pred, target_names=class_names, output_dict=True
    )

    _save_confusion_matrix(
        cm, class_names, best_name, results_dir / "confusion_matrix.png"
    )
    _save_model_comparison(benchmark_rows, results_dir / "model_comparison.png")
    _save_feature_importance(
        best_pipeline, feature_cols, results_dir / "feature_importance.png"
    )

    existing_labels: dict[str, dict] = {}
    if labels_json.exists():
        try:
            with open(labels_json, "r", encoding="utf-8") as f:
                existing_labels = json.load(f)
        except Exception:
            existing_labels = {}

    class_meta = {}
    for key in class_names:
        if key in CLASS_BY_KEY:
            class_meta[key] = CLASS_BY_KEY[key]
        elif key in existing_labels:
            class_meta[key] = existing_labels[key]
        else:
            class_meta[key] = {
                "key": key,
                "bangla": key,
                "token": key,
                "english": key,
                "guide": "Custom recorded sign",
            }

    artifact = {
        "pipeline": best_pipeline,
        "label_encoder": label_encoder,
        "class_meta": class_meta,
        "feature_names": feature_cols,
        "model_name": best_name,
        "test_accuracy": round(float(accuracy_score(y_test, best_pred)), 4),
        "macro_f1": round(best_score, 4),
    }
    joblib.dump(artifact, model_path)

    with open(labels_json, "w", encoding="utf-8") as f:
        json.dump(class_meta, f, ensure_ascii=False, indent=2)

    metrics_payload = {
        "best_model": best_name,
        "num_samples": int(len(df)),
        "num_classes": int(len(class_names)),
        "num_features": int(len(feature_cols)),
        "benchmark": benchmark_rows,
        "classification_report": report,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    _save_evaluation_report(
        benchmark_rows=benchmark_rows,
        report=report,
        class_names=class_names,
        class_meta=class_meta,
        best_name=best_name,
        num_samples=int(len(df)),
        num_features=int(len(feature_cols)),
        out_path=results_dir / "PROJECT_EVALUATION_REPORT.md",
    )

    print(f"\n[OK] Best Model: {best_name} (Macro-F1: {best_score:.4f})")
    print(f"[OK] Saved model -> {model_path}")
    print(f"[OK] Saved plots -> {results_dir}")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BdSL landmark classifier.")
    parser.add_argument("--dataset", type=Path, default=DATASET_CSV)
    args = parser.parse_args()
    train_and_evaluate(dataset_path=args.dataset)


if __name__ == "__main__":
    main()
