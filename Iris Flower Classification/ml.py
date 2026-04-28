from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


RAW_FEATURE_KEYS: List[str] = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


@dataclass
class ModelMetrics:
    accuracy: float
    confusion_matrix: List[List[int]]
    labels: List[str]


@dataclass
class TrainedArtifact:
    model_name: str
    pipeline: Pipeline
    label_encoder: LabelEncoder
    metrics: ModelMetrics

    def predict_one(self, features: Dict[str, Any]) -> Dict[str, Any]:
        x = np.array(
            [
                [
                    float(features["sepal_length"]),
                    float(features["sepal_width"]),
                    float(features["petal_length"]),
                    float(features["petal_width"]),
                ]
            ],
            dtype=float,
        )

        class_index = int(self.pipeline.predict(x)[0])
        proba = None
        if hasattr(self.pipeline, "predict_proba"):
            try:
                proba = self.pipeline.predict_proba(x)[0].tolist()
            except Exception:
                proba = None

        label = str(self.label_encoder.inverse_transform([class_index])[0])
        result: Dict[str, Any] = {"class_index": class_index, "label": label}
        if proba is not None:
            result["probabilities"] = {
                str(lbl): float(p)
                for lbl, p in zip(self.label_encoder.classes_.tolist(), proba)
            }
        return result


def project_dir() -> Path:
    return Path(__file__).resolve().parent


def default_csv_path() -> Path:
    # Be tolerant to common Kaggle naming.
    p1 = project_dir() / "iris.csv"
    p2 = project_dir() / "Iris.csv"
    return p1 if p1.exists() else p2


def artifact_path() -> Path:
    return project_dir() / "iris_model.pkl"


def metrics_path() -> Path:
    return project_dir() / "iris_metrics.json"


def _normalize_col(col: str) -> str:
    col = col.strip().lower()
    col = re.sub(r"[^a-z0-9]+", "_", col)
    return col.strip("_")


def _resolve_columns(df: pd.DataFrame) -> Tuple[Dict[str, str], str]:
    # Normalize columns for matching
    normalized = {_normalize_col(c): c for c in df.columns}

    def pick(*candidates: str) -> Optional[str]:
        for cand in candidates:
            if cand in normalized:
                return normalized[cand]
        return None

    mapping: Dict[str, str] = {}
    mapping["sepal_length"] = pick(
        "sepal_length",
        "sepal_length_cm",
        "sepallengthcm",
        "sepal_length_(cm)",
    )
    mapping["sepal_width"] = pick(
        "sepal_width",
        "sepal_width_cm",
        "sepalwidthcm",
        "sepal_width_(cm)",
    )
    mapping["petal_length"] = pick(
        "petal_length",
        "petal_length_cm",
        "petallengthcm",
        "petal_length_(cm)",
    )
    mapping["petal_width"] = pick(
        "petal_width",
        "petal_width_cm",
        "petalwidthcm",
        "petal_width_(cm)",
    )

    target_col = pick("species", "variety", "class", "target")

    missing_features = [k for k, v in mapping.items() if v is None]
    if missing_features:
        raise ValueError(
            "Missing required feature columns. Expected columns like: "
            "sepal_length, sepal_width, petal_length, petal_width. "
            f"Missing: {missing_features}. Found columns: {list(df.columns)}"
        )
    if target_col is None:
        # Fallback: if the CSV is the standard Iris dataset features-only,
        # generate a 'species' column from sklearn's bundled dataset.
        try:
            iris = load_iris(as_frame=True)
            iris_X = iris.data.to_numpy(dtype=float)
            iris_y = iris.target
            iris_labels = [str(iris.target_names[i]) for i in iris_y]

            ordered_feature_cols = [mapping[k] for k in RAW_FEATURE_KEYS]
            if all(c is not None for c in ordered_feature_cols):
                X_df = df[[str(c) for c in ordered_feature_cols]].to_numpy(dtype=float)
                if X_df.shape == iris_X.shape and np.allclose(X_df, iris_X, rtol=0.0, atol=1e-9):
                    # Mutate df in-place: add a supervised label column.
                    df["species"] = iris_labels
                    target_col = "species"
        except Exception:
            target_col = None

    if target_col is None:
        raise ValueError(
            "Missing target column. Your CSV has only feature columns. "
            "Use a Kaggle Iris dataset that includes a label column like 'Species'/'species', "
            "or add one. "
            f"Found columns: {list(df.columns)}"
        )

    return {k: str(v) for k, v in mapping.items()}, str(target_col)


def load_iris_csv(csv_path: str | Path | None = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = Path(os.getenv("IRIS_CSV_PATH", str(default_csv_path())))
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset at: {csv_path}. "
            "Place 'iris.csv' in this folder or set IRIS_CSV_PATH."
        )
    return pd.read_csv(csv_path)


def train_artifact(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainedArtifact:
    feature_cols, target_col = _resolve_columns(df)

    X = df[[feature_cols[k] for k in RAW_FEATURE_KEYS]].copy()
    y_raw = df[target_col].astype(str)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X.to_numpy(dtype=float),
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(
                    kernel="rbf",
                    C=2.0,
                    gamma="scale",
                    probability=True,
                    random_state=random_state,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    labels = label_encoder.classes_.tolist()
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(labels))))

    metrics = ModelMetrics(
        accuracy=acc,
        confusion_matrix=cm.astype(int).tolist(),
        labels=[str(x) for x in labels],
    )

    return TrainedArtifact(
        model_name="svc_rbf",
        pipeline=pipeline,
        label_encoder=label_encoder,
        metrics=metrics,
    )


def save_artifact(artifact: TrainedArtifact) -> None:
    joblib.dump(artifact, artifact_path())
    payload = {
        "model": artifact.model_name,
        "metrics": asdict(artifact.metrics),
    }
    metrics_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_artifact() -> TrainedArtifact:
    path = artifact_path()
    if not path.exists():
        raise FileNotFoundError(f"Missing model artifact: {path}. Run: python train_iris_model.py")
    artifact: TrainedArtifact = joblib.load(path)
    return artifact


def validate_and_clean_features(features: Dict[str, Any]) -> Dict[str, float]:
    cleaned: Dict[str, float] = {}
    for key in RAW_FEATURE_KEYS:
        if key not in features:
            raise ValueError(f"Missing feature: {key}")
        cleaned[key] = float(features[key])
    return cleaned
