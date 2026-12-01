"""AQORA inference API and input adapters.

Set ``AQI_DATA_SOURCE`` to ``manual``, ``replay``, or ``live``. The live
adapter is intentionally an interface only until a provider is selected.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import sys
from abc import ABC, abstractmethod
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / "ml-service/.env")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.features import build_single_row_features  # noqa: E402
from ml.metrics import AQI_BUCKETS  # noqa: E402


DATA_SOURCE = os.getenv("AQI_DATA_SOURCE", "manual").strip().lower()
if DATA_SOURCE not in {"manual", "replay", "live"}:
    raise RuntimeError("AQI_DATA_SOURCE must be one of: manual, replay, live")

def _configured_path(name: str, default: Path) -> Path:
    candidate = Path(os.getenv(name, str(default)))
    return candidate if candidate.is_absolute() else ROOT_DIR / candidate


MODEL_DIR = _configured_path("AQORA_MODEL_DIR", ROOT_DIR / "ml/models")
DATA_FILE = _configured_path("AQORA_CLEAN_DATA", ROOT_DIR / "ml/data/processed/clean.csv")
METADATA_FILE = MODEL_DIR / "final_models_metadata.json"
REGRESSION_FILE = MODEL_DIR / "aqi_regressor_final.joblib"
CLASSIFICATION_FILE = MODEL_DIR / "aqi_bucket_classifier_final.joblib"
EXPERIMENTS_FILE = ROOT_DIR / "ml/reports/experiments/experiments.json"
AQI_RANGE = (0.0, 2500.0)  # Broad sanity bound; raw training data includes AQI values above 500.
POLLUTANT_RANGE = (0.0, 2000.0)
CORE_COLUMNS = ["AQI", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
REQUIRED_COLUMNS = ["Date", *CORE_COLUMNS]
READING_WINDOW = 15  # 14 readings before day t plus the observed reading at t.
TEST_TARGET_START = pd.Timestamp("2020-01-01")

app = FastAPI(title="AQORA ML Service", version="1.1.0")
ML_SERVICE_TOKEN = os.getenv("ML_SERVICE_TOKEN")
cors_origins = [origin.strip() for origin in os.getenv(
    "ML_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173"
).split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def require_service_token(request: Request, call_next):
    if ML_SERVICE_TOKEN and request.url.path != "/health":
        expected = f"Bearer {ML_SERVICE_TOKEN}".encode()
        supplied = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(supplied, expected):
            return JSONResponse({"detail": "Invalid service token."}, status_code=401)
    return await call_next(request)


class InputAdapter(ABC):
    @abstractmethod
    def get_readings(self, city: str, body: dict[str, Any], raw_body: bytes,
                     content_type: str) -> pd.DataFrame:
        """Return validated chronological readings for one city."""


class ManualAdapter(InputAdapter):
    """Accept JSON readings or pasted/uploaded CSV text."""

    def get_readings(self, city: str, body: dict[str, Any], raw_body: bytes,
                     content_type: str) -> pd.DataFrame:
        if "text/csv" in content_type or "application/csv" in content_type:
            try:
                frame = pd.read_csv(io.StringIO(raw_body.decode("utf-8-sig")))
            except (UnicodeDecodeError, pd.errors.ParserError) as exc:
                raise HTTPException(422, detail=f"Could not parse CSV: {exc}") from exc
        else:
            readings = body.get("readings")
            if readings is None and isinstance(body.get("last_14_days"), list) and isinstance(body.get("current_day"), dict):
                readings = [*body["last_14_days"], body["current_day"]]
            if readings is None and isinstance(body.get("history"), list) and isinstance(body.get("current_day"), dict):
                readings = [*body["history"], body["current_day"]]
            if not isinstance(readings, list):
                raise HTTPException(422, detail=(
                    "Manual input must include a 'readings' array with 15 daily rows, "
                    "or 'last_14_days' plus 'current_day'."
                ))
            frame = pd.DataFrame(readings)
        return _validate_readings(frame, city, strict_missing=True)


class DatasetReplayAdapter(InputAdapter):
    """Replay historical held-out forecast origins as if they were current."""

    def __init__(self, source_data: pd.DataFrame):
        self.data = source_data

    def get_readings(self, city: str, body: dict[str, Any], raw_body: bytes,
                     content_type: str) -> pd.DataFrame:
        replay_date = body.get("replay_date")
        if not replay_date:
            raise HTTPException(422, detail="Replay mode requires 'replay_date' (the last observed day, YYYY-MM-DD).")
        try:
            origin = pd.Timestamp(replay_date).normalize()
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, detail="replay_date must be a valid date in YYYY-MM-DD format.") from exc
        city_rows = self.data.loc[self.data["City"].astype(str).eq(city)].sort_values("Date")
        origin_rows = city_rows.loc[city_rows["Date"].eq(origin)]
        if origin_rows.empty:
            raise HTTPException(404, detail=f"No {city} reading is available on replay date {origin.date()}.")
        if origin < TEST_TARGET_START - pd.Timedelta(days=1):
            raise HTTPException(422, detail="Replay dates must forecast a target date in the held-out 2020 test period or later.")
        if origin >= city_rows["Date"].max():
            raise HTTPException(422, detail="Replay date must have a next-day forecast origin inside the available dataset.")
        dates = pd.date_range(origin - pd.Timedelta(days=READING_WINDOW - 1), origin, freq="D")
        window = city_rows.loc[city_rows["Date"].between(dates.min(), origin)].copy()
        if not pd.DatetimeIndex(window["Date"]).equals(dates):
            raise HTTPException(422, detail=f"Replay history for {city} on {origin.date()} does not contain {READING_WINDOW} consecutive calendar days.")
        # Dataset nulls are retained for the model's fitted training imputers.
        # Range violations and required AQI/date omissions are still rejected.
        return _validate_readings(window, city, strict_missing=False)


class LiveAdapter(InputAdapter):
    """Provider hook for a future live AQI API integration.

    TODO: implement after the user selects a free provider and supplies its
    documented endpoint, authentication method, and field mapping. Do not
    guess a provider URL or API key.
    """

    def get_readings(self, city: str, body: dict[str, Any], raw_body: bytes,
                     content_type: str) -> pd.DataFrame:
        raise HTTPException(501, detail=(
            "Live air-quality input is not configured. Select manual or replay mode, "
            "or provide a documented provider before implementing the live adapter."
        ))


def _validate_readings(frame: pd.DataFrame, city: str, strict_missing: bool) -> pd.DataFrame:
    if frame.empty:
        raise HTTPException(422, detail="No reading rows were supplied.")
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise HTTPException(422, detail=f"Missing required columns: {', '.join(missing_columns)}.")
    frame = frame.copy()
    if "City" in frame:
        frame["City"] = frame["City"].astype("string").str.strip()
        mismatched = frame.loc[frame["City"].notna() & frame["City"].ne(city), "City"].dropna().unique().tolist()
        if mismatched:
            raise HTTPException(422, detail=f"Every CSV/JSON row must match selected city '{city}'. Found: {mismatched[:5]}.")
    frame["City"] = city
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    if frame["Date"].isna().any():
        bad_rows = (frame.index[frame["Date"].isna()] + 1).tolist()
        raise HTTPException(422, detail=f"Invalid or missing Date in input row(s): {bad_rows[:10]}.")
    if frame["Date"].duplicated().any():
        dates = frame.loc[frame["Date"].duplicated(keep=False), "Date"].dt.strftime("%Y-%m-%d").unique().tolist()
        raise HTTPException(422, detail=f"Duplicate dates are not allowed: {dates[:5]}.")
    frame = frame.sort_values("Date").reset_index(drop=True)
    if len(frame) != READING_WINDOW:
        raise HTTPException(422, detail=(
            f"Expected exactly {READING_WINDOW} consecutive daily rows: 14 days before the forecast date plus the current day; got {len(frame)}."
        ))
    expected_dates = pd.date_range(frame["Date"].iloc[0], periods=READING_WINDOW, freq="D")
    if not pd.DatetimeIndex(frame["Date"]).equals(expected_dates):
        missing_dates = expected_dates.difference(pd.DatetimeIndex(frame["Date"])).strftime("%Y-%m-%d").tolist()
        raise HTTPException(422, detail=f"Readings must cover consecutive calendar days; missing date(s): {missing_dates[:10]}.")

    for column in CORE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        missing_mask = frame[column].isna()
        if strict_missing and missing_mask.any():
            missing_dates = frame.loc[missing_mask, "Date"].dt.strftime("%Y-%m-%d").tolist()
            raise HTTPException(422, detail=f"Missing or non-numeric '{column}' value on: {missing_dates[:10]}.")
        values = frame[column].dropna()
        low, high = AQI_RANGE if column == "AQI" else POLLUTANT_RANGE
        invalid = values.loc[(values < low) | (values > high)]
        if not invalid.empty:
            details = [f"{frame.loc[index, 'Date'].date()}: {value}" for index, value in invalid.items()]
            raise HTTPException(422, detail=f"'{column}' must be between {low:g} and {high:g}; invalid value(s): {details[:5]}.")

    if "AQI_Bucket" not in frame:
        frame["AQI_Bucket"] = pd.NA
    # This feature builder requires the training label column in the source,
    # although it does not use that label as a prediction input.
    if frame["AQI_Bucket"].isna().any():
        frame["AQI_Bucket"] = frame["AQI"].map(_bucket_for_aqi)
    if strict_missing:
        missing_extra = [column for column in ["AQI_Bucket"] if frame[column].isna().any()]
        if missing_extra:
            raise HTTPException(422, detail=f"Missing values in required column(s): {', '.join(missing_extra)}.")
    return frame


def _bucket_for_aqi(value: float | None) -> str | None:
    if value is None or pd.isna(value):
        return None
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


def _load_dataset() -> pd.DataFrame:
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Cleaned AQI data not found: {DATA_FILE}")
    data = pd.read_csv(DATA_FILE, parse_dates=["Date"])
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce").dt.normalize()
    data["City"] = data["City"].astype("string").str.strip()
    return data.dropna(subset=["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)


class Runtime:
    def __init__(self) -> None:
        self.data: pd.DataFrame | None = None
        self.regression_model: Any = None
        self.classification_model: Any = None
        self.metadata: dict[str, Any] = {}
        self.regression_features: list[str] = []
        self.classification_features: list[str] = []
        self.city_categories: list[str] = []
        self.interval_radius: float = 0.0
        self.model_version = "unavailable"
        self.load_error: str | None = None
        self.manual = ManualAdapter()
        self.live = LiveAdapter()

    def load(self) -> None:
        try:
            # Importing the module registers the wrapper classes used by joblib.
            import ml.run_experiments  # noqa: F401
            self.data = _load_dataset()
            self.metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
            self.regression_model = joblib.load(REGRESSION_FILE)
            self.classification_model = joblib.load(CLASSIFICATION_FILE)
            self.regression_features = self.metadata["regression"]["feature_columns"]
            self.classification_features = self.metadata["classification"]["feature_columns"]
            self.city_categories = [name.removeprefix("city_") for name in self.regression_features if name.startswith("city_")]
            if not self.city_categories:
                self.city_categories = sorted(self.data["City"].astype(str).unique())
            interval_metadata = self.metadata.get("prediction_interval", {})
            if interval_metadata.get("interval_radius_AQI") is not None:
                self.interval_radius = float(interval_metadata["interval_radius_AQI"])
            elif EXPERIMENTS_FILE.is_file():
                report = json.loads(EXPERIMENTS_FILE.read_text(encoding="utf-8"))
                self.interval_radius = float(report["conformal"]["interval_radius_AQI"])
            if self.interval_radius <= 0:
                raise ValueError("The calibrated prediction interval is missing; rerun python -m ml.run_experiments.")
            digest = hashlib.sha256()
            for path in (REGRESSION_FILE, CLASSIFICATION_FILE, METADATA_FILE):
                digest.update(path.read_bytes())
            self.model_version = f"final-{digest.hexdigest()[:12]}"
            self.load_error = None
        except Exception as exc:  # health remains available when artifacts are not mounted
            self.load_error = f"{type(exc).__name__}: {exc}"

    @property
    def adapter(self) -> InputAdapter:
        if DATA_SOURCE == "manual":
            return self.manual
        if DATA_SOURCE == "replay":
            if self.data is None:
                raise HTTPException(503, detail="Replay dataset is not loaded.")
            return DatasetReplayAdapter(self.data)
        return self.live


runtime = Runtime()


@app.on_event("startup")
def startup() -> None:
    runtime.load()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok", "service": "aqora-ml-service", "data_source": DATA_SOURCE,
        "models": "ready" if runtime.load_error is None else "unavailable",
        "model_version": runtime.model_version,
        "detail": runtime.load_error,
    }


@app.get("/config")
def config() -> dict[str, Any]:
    if runtime.data is None:
        return {"data_source": DATA_SOURCE, "models_ready": runtime.load_error is None,
                "history_rows_required": READING_WINDOW, "prior_days_required": READING_WINDOW - 1,
                "replay_start_date": "2020-01-01", "replay_end_date": None}
    latest = runtime.data["Date"].max()
    last_origin = latest - pd.Timedelta(days=1)
    return {"data_source": DATA_SOURCE, "models_ready": runtime.load_error is None,
            "history_rows_required": READING_WINDOW, "prior_days_required": READING_WINDOW - 1,
            "replay_start_date": "2019-12-31", "replay_end_date": last_origin.strftime("%Y-%m-%d"),
            "model_version": runtime.model_version}


@app.get("/cities")
def cities() -> dict[str, Any]:
    if runtime.data is None:
        raise HTTPException(503, detail="The reference AQI dataset is not loaded.")
    known = set(runtime.data["City"].astype(str))
    trained = set(runtime.city_categories)
    return {"cities": sorted(known & trained), "data_source": DATA_SOURCE}


@app.get("/history")
def history(city: str = Query(..., min_length=1), days: int = Query(14, ge=1, le=365),
            end_date: date | None = None) -> dict[str, Any]:
    if runtime.data is None:
        raise HTTPException(503, detail="The reference AQI dataset is not loaded.")
    city_rows = runtime.data.loc[runtime.data["City"].astype(str).eq(city)].sort_values("Date")
    if city_rows.empty:
        raise HTTPException(404, detail=f"Unknown city '{city}'. Use GET /cities for available cities.")
    end = pd.Timestamp(end_date) if end_date else city_rows["Date"].max()
    rows = city_rows.loc[city_rows["Date"].le(end)].tail(days)
    if rows.empty:
        raise HTTPException(404, detail=f"No history for {city} through {end.date()}.")
    values = json.loads(rows.to_json(orient="records", date_format="iso"))
    for row in values:
        row["Date"] = pd.Timestamp(row["Date"]).strftime("%Y-%m-%d")
    return {"city": city, "days_requested": days, "rows_returned": len(values),
            "start_date": values[0]["Date"], "end_date": values[-1]["Date"], "readings": values}


def _ensure_ready() -> None:
    if runtime.load_error or runtime.regression_model is None or runtime.classification_model is None:
        raise HTTPException(503, detail=f"Trained model artifacts are not ready: {runtime.load_error or 'not loaded'}")


def _importance_for_regression(model: Any, row: pd.DataFrame) -> list[dict[str, Any]]:
    selected = model
    if hasattr(model, "group_map"):
        group = model.group_map.get(str(row["City"].iloc[0]))
        selected = model.models.get(group, model.fallback)
        features = list(model.feature_columns)
    else:
        features = list(getattr(model, "feature_columns", []))
    estimator = selected.named_steps.get("model", selected) if hasattr(selected, "named_steps") else selected
    values = getattr(estimator, "feature_importances_", None)
    if values is None and hasattr(estimator, "estimator_"):
        values = getattr(estimator.estimator_, "feature_importances_", None)
    if values is None:
        return []
    # SimpleImputer drops columns that were entirely missing in a city cluster's
    # training slice. Map the estimator's shorter importance vector back to the
    # input feature names using the fitted imputer mask.
    if len(values) != len(features) and hasattr(selected, "named_steps"):
        imputer = next((step for step in selected.named_steps.values()
                        if hasattr(step, "statistics_") and len(step.statistics_) == len(features)), None)
        if imputer is not None:
            features = [feature for feature, statistic in zip(features, imputer.statistics_)
                        if not pd.isna(statistic)]
    if len(values) != len(features):
        return []
    contributions = None
    if hasattr(selected, "named_steps") and hasattr(estimator, "get_booster"):
        imputer = next((step for step in selected.named_steps.values()
                        if hasattr(step, "statistics_") and len(step.statistics_) == len(model.feature_columns)), None)
        try:
            import xgboost as xgb
            transformed = selected.named_steps.get("imputer").transform(row[model.feature_columns])
            contributions = estimator.get_booster().predict(xgb.DMatrix(transformed), pred_contribs=True)[0][:-1]
        except (AttributeError, ImportError, ValueError):
            contributions = None
        if contributions is not None and imputer is not None:
            features = [feature for feature, statistic in zip(model.feature_columns, imputer.statistics_)
                        if not pd.isna(statistic)]
            if len(contributions) != len(features):
                contributions = None
    if contributions is None:
        ranked = np.argsort(np.asarray(values, dtype=float))[::-1]
        return [{"feature": features[index], "importance": float(values[index]), "contribution": None,
                 "value": _json_number(row.iloc[0].get(features[index]))}
                for index in ranked[:5] if values[index] > 0]
    ranked = np.argsort(np.abs(contributions))[::-1]
    return [{"feature": features[index], "importance": float(values[index]),
             "contribution": float(contributions[index]),
             "value": _json_number(row.iloc[0].get(features[index]))}
            for index in ranked[:5] if values[index] > 0]


def _json_number(value: Any) -> float | None:
    return None if pd.isna(value) else float(value)


def _predict(city: str, body: dict[str, Any], raw_body: bytes, content_type: str) -> dict[str, Any]:
    _ensure_ready()
    if runtime.data is None:
        raise HTTPException(503, detail="The cleaned reference dataset is not available.")
    if city not in set(runtime.data["City"].astype(str)):
        raise HTTPException(404, detail=f"Unknown city '{city}'. Use GET /cities for available cities.")
    if city not in runtime.city_categories:
        raise HTTPException(422, detail=f"'{city}' was not represented in model training. Choose a city returned by GET /cities.")
    readings = runtime.adapter.get_readings(city, body, raw_body, content_type)
    try:
        current = readings.iloc[-1]
        history_rows = readings.iloc[:-1]
        engineered = build_single_row_features(history_rows, current, city_categories=runtime.city_categories)
        model_frame = engineered.copy()
        model_frame["City"] = city
        reg_pred = float(np.asarray(runtime.regression_model.predict(model_frame))[0])
        probability = np.asarray(runtime.classification_model.predict_proba(model_frame), dtype=float)[0]
    except HTTPException:
        raise
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise HTTPException(422, detail=f"Could not build prediction features from these readings: {exc}") from exc
    if len(probability) != len(AQI_BUCKETS) or not np.isfinite(probability).all():
        raise HTTPException(500, detail="Classifier returned invalid class probabilities.")
    probability = probability / probability.sum()
    predicted_index = int(np.argmax(probability))
    origin = pd.Timestamp(current["Date"]).date()
    radius = runtime.interval_radius
    return {
        "city": city,
        "forecast_origin_date": origin.isoformat(),
        "prediction_date": (origin + timedelta(days=1)).isoformat(),
        "aqi_prediction": reg_pred,
        "aqi_bucket": AQI_BUCKETS[predicted_index],
        "class_probabilities": {label: float(probability[index]) for index, label in enumerate(AQI_BUCKETS)},
        "prediction_interval": {"coverage": 0.80, "lower": max(0.0, reg_pred - radius),
                                "upper": reg_pred + radius, "radius_aqi": radius},
        "top_features": _importance_for_regression(runtime.regression_model, model_frame),
        "feature_importance_note": "Per-prediction XGBoost TreeSHAP contributions when available; otherwise model-level tree importances. Contributions describe the model, not causal effects.",
        "model_version": runtime.model_version,
        "data_source": DATA_SOURCE,
    }


@app.post("/predict")
async def predict(request: Request, city: str | None = Query(None)) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "application/json").lower()
    raw = await request.body()
    body: dict[str, Any] = {}
    if "json" in content_type:
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise HTTPException(400, detail=f"Invalid JSON request body: {exc.msg}.") from exc
        if not isinstance(body, dict):
            raise HTTPException(422, detail="JSON request body must be an object.")
    selected_city = city or body.get("city")
    if not isinstance(selected_city, str) or not selected_city.strip():
        raise HTTPException(422, detail="Provide a city in the JSON body or city query parameter.")
    selected_city = selected_city.strip()
    if DATA_SOURCE == "replay" and "replay_date" not in body:
        raise HTTPException(422, detail="Replay mode requires a JSON body containing city and replay_date.")
    if DATA_SOURCE == "manual" and "replay_date" in body:
        raise HTTPException(422, detail="This service is in manual mode. Set AQI_DATA_SOURCE=replay to forecast from a replay_date.")
    if DATA_SOURCE == "manual" and not ("json" in content_type or "text/csv" in content_type or "application/csv" in content_type):
        raise HTTPException(415, detail="Use application/json or text/csv content type.")
    return _predict(selected_city, body, raw, content_type)
