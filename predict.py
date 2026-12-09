"""Load the selected pipeline and predict a single water sample."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "water_potability_best_f1.joblib"


def load_model(model_path: str | Path = DEFAULT_MODEL):
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict) and "model" in bundle:
        return bundle["model"], bundle.get("metadata", {})
    # Also accept a plain sklearn Pipeline saved by an earlier training run.
    return bundle, {}


def predict_sample(values: Mapping[str, float], model_path: str | Path = DEFAULT_MODEL) -> dict:
    model, metadata = load_model(model_path)
    expected = metadata.get("feature_names") or list(values.keys())
    missing = [column for column in expected if column not in values]
    if missing:
        raise ValueError(f"Missing required input features: {missing}")
    sample = pd.DataFrame([{column: float(values[column]) for column in expected}])
    prediction = int(model.predict(sample)[0])
    probability = float(model.predict_proba(sample)[0, 1])
    return {
        "prediction": prediction,
        "label": "Potable (class 1)" if prediction == 1 else "Non-potable (class 0)",
        "potable_probability": probability,
        "model_selection": metadata.get("best_by_potable_f1", "Saved model"),
        "warning": "Model output is educational screening only, not proof of drinking-water safety.",
    }


if __name__ == "__main__":
    model, metadata = load_model()
    sample = metadata.get("sample_reading")
    if not sample:
        raise SystemExit("No saved sample reading found. Run: python src/train_model.py")
    print(predict_sample(sample))
