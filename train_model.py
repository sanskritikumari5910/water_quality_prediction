"""Train and evaluate water potability classification models.

Run from the repository root:
    python src/train_model.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "water_potability.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
RANDOM_STATE = 42
TARGET = "Potability"


def build_models(feature_names: list[str]) -> dict[str, Pipeline]:
    """Create preprocessing + estimator pipelines; imputation fits on train only."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DecisionTreeClassifier(
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                        max_depth=10,
                        min_samples_leaf=5,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        random_state=RANDOM_STATE,
                        class_weight="balanced_subsample",
                        min_samples_leaf=2,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Target column {TARGET!r} is missing from {DATA_PATH}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Potability must contain only 0 (non-potable) and 1 (potable).")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    rows: list[dict[str, float | str]] = []
    fitted: dict[str, Pipeline] = {}
    confusions: dict[str, list[list[int]]] = {}
    reports: list[str] = []

    for name, pipeline in build_models(list(X.columns)).items():
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        probability = pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, prediction),
            "Precision (potable=1)": precision_score(y_test, prediction, zero_division=0),
            "Recall (potable=1)": recall_score(y_test, prediction, zero_division=0),
            "F1 (potable=1)": f1_score(y_test, prediction, zero_division=0),
            "Macro F1": f1_score(y_test, prediction, average="macro", zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probability),
        }
        rows.append(metrics)
        fitted[name] = pipeline
        confusions[name] = confusion_matrix(y_test, prediction).tolist()
        reports.append(
            f"{'=' * 72}\n{name}\n{'=' * 72}\n"
            + classification_report(
                y_test,
                prediction,
                target_names=["Non-potable (0)", "Potable (1)"],
                digits=4,
                zero_division=0,
            )
            + f"\nConfusion matrix (rows=true, columns=predicted):\n{confusions[name]}\n"
        )

    metrics_df = pd.DataFrame(rows).sort_values("F1 (potable=1)", ascending=False)
    metrics_df.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    (REPORT_DIR / "classification_reports.txt").write_text("\n".join(reports), encoding="utf-8")
    (REPORT_DIR / "confusion_matrices.json").write_text(
        json.dumps(confusions, indent=2), encoding="utf-8"
    )

    # The primary artifact is chosen by potable-class F1, the positive class of interest.
    best_f1_name = metrics_df.iloc[0]["Model"]
    best_accuracy_name = metrics_df.sort_values("Accuracy", ascending=False).iloc[0]["Model"]
    metadata = {
        "target": TARGET,
        "positive_class": 1,
        "positive_class_label": "Potable",
        "feature_names": list(X.columns),
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "best_by_potable_f1": best_f1_name,
        "best_by_accuracy": best_accuracy_name,
        "metrics": metrics_df.to_dict(orient="records"),
    }
    joblib.dump(
        {"model": fitted[best_f1_name], "metadata": metadata},
        MODEL_DIR / "water_potability_best_f1.joblib",
    )
    joblib.dump(
        {"model": fitted[best_accuracy_name], "metadata": metadata},
        MODEL_DIR / "water_potability_best_accuracy.joblib",
    )
    for name, pipeline in fitted.items():
        slug = name.lower().replace(" ", "_")
        joblib.dump(pipeline, MODEL_DIR / f"{slug}.joblib")

    # Figure 1: target distribution.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    counts = y.value_counts().reindex([0, 1])
    bars = ax.bar(["Non-potable (0)", "Potable (1)"], counts.values, color=["#2563EB", "#16A34A"])
    ax.set_title("Potability class distribution")
    ax.set_ylabel("Number of samples")
    ax.bar_label(bars, fmt="%d", padding=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: missing values before preprocessing.
    missing = df.isna().sum().drop(TARGET)
    missing = missing[missing > 0].sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.barh(missing.index, missing.values, color="#0EA5E9")
    ax.set_title("Missing values in input features")
    ax.set_xlabel("Missing entries")
    ax.bar_label(bars, fmt="%d", padding=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "missing_values.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: positive-class F1 and accuracy comparison.
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = np.arange(len(metrics_df))
    width = 0.34
    ax.bar(x - width / 2, metrics_df["Accuracy"], width, label="Accuracy", color="#2563EB")
    ax.bar(x + width / 2, metrics_df["F1 (potable=1)"], width, label="F1 (potable=1)", color="#16A34A")
    ax.set_xticks(x, metrics_df["Model"], rotation=8, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Held-out test performance")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: confusion matrices for all three models.
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7))
    for ax, (name, matrix) in zip(axes, confusions.items()):
        mat = np.asarray(matrix)
        image = ax.imshow(mat, cmap="Blues")
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"], fontsize=8)
        ax.set_yticks([0, 1], ["True 0", "True 1"], fontsize=8)
        for (r, c), value in np.ndenumerate(mat):
            ax.text(c, r, str(value), ha="center", va="center", color="#111827", fontsize=10)
    fig.suptitle("Confusion matrices on the test set", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: native Random Forest impurity-based feature importance.
    rf = fitted["Random Forest"].named_steps["model"]
    importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    bars = ax.barh(importance.index, importance.values, color="#0F766E")
    ax.set_title("Random Forest feature importance")
    ax.set_xlabel("Mean decrease in impurity (relative importance)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Sample reading uses training-set medians only; it is illustrative, not a lab result.
    sample = X_train.median(numeric_only=True).to_frame().T
    best_model = fitted[best_f1_name]
    sample_prediction = int(best_model.predict(sample)[0])
    sample_probability = float(best_model.predict_proba(sample)[0, 1])
    metadata["sample_reading"] = sample.iloc[0].to_dict()
    metadata["sample_prediction"] = sample_prediction
    metadata["sample_potable_probability"] = sample_probability
    (REPORT_DIR / "run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Re-save best artifacts with complete run metadata.
    joblib.dump({"model": fitted[best_f1_name], "metadata": metadata}, MODEL_DIR / "water_potability_best_f1.joblib")
    joblib.dump({"model": fitted[best_accuracy_name], "metadata": metadata}, MODEL_DIR / "water_potability_best_accuracy.joblib")

    print("Dataset shape:", df.shape)
    print("Missing values:\n", df.isna().sum().to_string())
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("Train/test sizes:", len(X_train), len(X_test))
    print("\nModel metrics:\n", metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nBest positive-class F1 model: {best_f1_name}")
    print(f"Best accuracy model: {best_accuracy_name}")
    print(f"Sample prediction: {sample_prediction}; P(potable=1)={sample_probability:.4f}")
    print("Saved models to", MODEL_DIR)


if __name__ == "__main__":
    main()
