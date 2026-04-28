from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: List[str] = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
CATEGORICAL_FEATURES: List[str] = ["ocean_proximity"]
TARGET_COLUMN = "median_house_value"


@dataclass
class ModelMetrics:
    rmse: float
    r2: float
    top_features: Optional[List[Dict[str, Any]]] = None


@dataclass
class TrainedArtifact:
    model_name: str
    pipeline: Pipeline
    metrics: ModelMetrics

    def predict_one(self, features: Dict[str, Any]) -> float:
        row = pd.DataFrame([features])
        pred = self.pipeline.predict(row)
        return float(pred[0])


def project_dir() -> Path:
    return Path(__file__).resolve().parent


def default_csv_path() -> Path:
    return project_dir() / "housing.csv"


def artifact_path() -> Path:
    return project_dir() / "housing_model.pkl"


def metrics_path() -> Path:
    return project_dir() / "housing_metrics.json"


def load_housing_csv(csv_path: str | Path | None = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = Path(os.getenv("HOUSING_CSV_PATH", str(default_csv_path())))
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset at: {csv_path}. "
            "Place 'housing.csv' in this folder or set HOUSING_CSV_PATH."
        )
    return pd.read_csv(csv_path)


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> ModelMetrics:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return ModelMetrics(rmse=rmse, r2=r2)


def _top_features_from_rf(pipeline: Pipeline, top_k: int = 10) -> Optional[List[Dict[str, Any]]]:
    try:
        rf_model: RandomForestRegressor = pipeline.named_steps["model"]
        preprocess: ColumnTransformer = pipeline.named_steps["preprocess"]
        feature_names = preprocess.get_feature_names_out()
        importance = rf_model.feature_importances_
        pairs = (
            pd.Series(importance, index=feature_names)
            .sort_values(ascending=False)
            .head(top_k)
        )
        return [
            {"feature": str(name), "importance": float(val)}
            for name, val in pairs.items()
        ]
    except Exception:
        return None


def train_artifact(
    df: pd.DataFrame,
    model_name: str = "random_forest",
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainedArtifact:
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    y = df[TARGET_COLUMN]
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = build_preprocessor()

    if model_name == "linear_regression":
        model = LinearRegression()
    elif model_name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        raise ValueError("model_name must be 'linear_regression' or 'random_forest'")

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    metrics = _evaluate(y_test.to_numpy(), y_pred)

    if model_name == "random_forest":
        metrics.top_features = _top_features_from_rf(pipeline)

    return TrainedArtifact(model_name=model_name, pipeline=pipeline, metrics=metrics)


def save_artifact(artifact: TrainedArtifact) -> None:
    joblib.dump(artifact, artifact_path())
    metrics_payload = {
        "model": artifact.model_name,
        "metrics": asdict(artifact.metrics),
    }
    metrics_path().write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")


def load_artifact() -> TrainedArtifact:
    path = artifact_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Missing model artifact: {path}. Run: python train_housing_model.py"
        )
    artifact: TrainedArtifact = joblib.load(path)
    return artifact


def validate_and_clean_features(features: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}

    for key in NUMERIC_FEATURES:
        if key not in features:
            raise ValueError(f"Missing numeric feature: {key}")
        cleaned[key] = float(features[key])

    for key in CATEGORICAL_FEATURES:
        if key not in features:
            raise ValueError(f"Missing categorical feature: {key}")
        cleaned[key] = str(features[key])

    return cleaned
