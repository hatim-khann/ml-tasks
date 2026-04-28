# Iris Flower Classification

A minimal end-to-end classification project:
- Train an Iris classifier and save it to `iris_model.pkl`
- Serve a FastAPI app with a single HTML UI (in `templet/`)
- Expose `/predict` and `/metrics` endpoints

## Project Layout
- `app.py` — FastAPI app (serves UI + API)
- `ml.py` — CSV loading, preprocessing, training helpers, validation
- `train_iris_model.py` — trains and writes the saved artifact + metrics
- `templet/index.html` — single-page UI
- `Iris.csv` — dataset (your local file)
- `iris_model.pkl` — trained model artifact (generated)
- `iris_metrics.json` — metrics (generated)

## Setup

### 1) Create/activate a virtual environment (recommended)
From the parent folder (`Arch-second month`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies
```powershell
cd "./Iris Flower Classification"
pip install -r requirements.txt
```

## Train the Model
This creates/overwrites `iris_model.pkl` and `iris_metrics.json`.

```powershell
cd "./Iris Flower Classification"
python train_iris_model.py
```

Notes about `Iris.csv`:
- If your CSV contains a target column like `species`/`Species`, training uses it normally.
- If your CSV has **only the 4 feature columns** (sepal/petal measurements) and matches the canonical sklearn Iris dataset order/values, the training script can safely auto-generate labels.
- Otherwise, you must provide a labeled dataset (add a `species` column).

## Run the Web App
The app loads `iris_model.pkl` at startup.

```powershell
cd "./Iris Flower Classification"
python app.py 8001
```

Open:
- http://127.0.0.1:8001/

If the port is busy on your machine, use another port.

## API
- `GET /` — HTML UI
- `GET /metrics` — model metrics JSON (accuracy, labels, confusion matrix)
- `POST /predict` — predict iris species (includes probabilities)

Example request body for `/predict`:

```json
{
  "features": {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }
}
```

## Troubleshooting
- **PowerShell path issues (spaces):** wrap paths in quotes, e.g. `cd "Iris Flower Classification"`.
- **Port already in use (WinError 10048):** switch ports: `python app.py 8002`.
- **Model not found:** run training first: `python train_iris_model.py`.
