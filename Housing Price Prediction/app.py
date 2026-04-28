from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from ml import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TrainedArtifact,
    artifact_path,
    default_csv_path,
    load_artifact,
    validate_and_clean_features,
)


PROJECT_DIR = Path(__file__).resolve().parent

_artifact: Optional[TrainedArtifact] = None
_load_error: Optional[str] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _artifact, _load_error
    try:
        _artifact = load_artifact()
        _load_error = None
    except Exception as exc:  # noqa: BLE001
        _artifact = None
        _load_error = str(exc)
    yield


app = FastAPI(title="Housing Price Prediction", lifespan=lifespan)


def _ensure_ready() -> TrainedArtifact:
    if _load_error:
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Model artifact not available.",
                "error": _load_error,
                "artifact_expected": str(artifact_path()),
                "csv_hint": str(default_csv_path()),
                "expected_columns": NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN],
                "next_step": "Run: python train_housing_model.py",
            },
        )
    if _artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return _artifact


@app.get("/")
def index() -> FileResponse:
    return FileResponse(PROJECT_DIR / "templet" / "index.html")


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    artifact = _ensure_ready()
    return {
        "model": artifact.model_name,
        "rmse": artifact.metrics.rmse,
        "r2": artifact.metrics.r2,
        "top_features": artifact.metrics.top_features,
    }


@app.post("/predict")
def predict(payload: Dict[str, Any]) -> Dict[str, Any]:
    artifact = _ensure_ready()

    features = payload.get("features")
    if not isinstance(features, dict):
        raise HTTPException(status_code=400, detail="'features' must be an object")

    try:
        cleaned = validate_and_clean_features(features)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pred = artifact.predict_one(cleaned)
    return {"model": artifact.model_name, "prediction": pred}


if __name__ == "__main__":
    import uvicorn

    # Allow: `python app.py 8001` or `$env:PORT=8001; python app.py`
    port = int(os.getenv("PORT", "8000"))
    if len(sys.argv) >= 2:
        port = int(sys.argv[1])

    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=False)
