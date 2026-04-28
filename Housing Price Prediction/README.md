# Housing Price Prediction

A minimal end-to-end regression project:
- Train a model and save it to `housing_model.pkl`
- Serve a FastAPI app with a simple HTML UI (in `templet/`)
- Expose `/predict` and `/metrics` endpoints

## Project Layout
- `app.py` — FastAPI app (serves UI + API)
- `ml.py` — data loading, preprocessing, training helpers, validation
- `train_housing_model.py` — trains and writes the saved artifact + metrics
- `templet/index.html` — single-page UI
- `housing.csv` — dataset
- `housing_model.pkl` — trained model artifact (generated)
- `housing_metrics.json` — metrics (generated)

## Setup

### 1) Create/activate a virtual environment (recommended)
From the parent folder (`Arch-second month`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies
```powershell
cd "./Housing Price Prediction"
pip install -r requirements.txt
```

## Train the Model
This creates/overwrites `housing_model.pkl` and `housing_metrics.json`.

```powershell
cd "./Housing Price Prediction"
python train_housing_model.py
```

## Run the Web App
The app loads `housing_model.pkl` at startup.

```powershell
cd "./Housing Price Prediction"
python app.py 8000
```

Open:
- http://127.0.0.1:8000/

If port `8000` is busy on your machine, use another port (for example `8001`).

## API
- `GET /` — HTML UI
- `GET /metrics` — model metrics JSON
- `POST /predict` — predict price

Example request body for `/predict`:

```json
{
  "features": {
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 41,
    "total_rooms": 880,
    "total_bedrooms": 129,
    "population": 322,
    "households": 126,
    "median_income": 8.3252,
    "ocean_proximity": "NEAR BAY"
  }
}
```

## Troubleshooting
- **PowerShell path issues (spaces):** always wrap paths in quotes, e.g. `cd "Housing Price Prediction"`.
- **Port already in use (WinError 10048):** start the server on another port: `python app.py 8001`.
- **Model not found:** run training first: `python train_housing_model.py`.
