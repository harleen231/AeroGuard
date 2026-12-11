"""
AeroGuard - FastAPI REST API Backend
Exposes endpoints for RUL prediction, conformal uncertainty estimation,
fleet health monitoring, SHAP explainability, and model evaluation metrics.
Run locally with: uvicorn api:app --host 127.0.0.1 --port 8000
"""

from typing import Any, Dict, List, Optional
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

import preprocessing as prep
import explainability as xai
import hyperparameter_tuning as hpt
import uncertainty as unc
from prediction import get_predictor

app = FastAPI(
    title="AeroGuard Predictive Maintenance API",
    description="REST API for NASA C-MAPSS FD001 Turbofan RUL Prediction, Conformal Uncertainty, and SHAP Explainability",
    version="2.5.0"
)

# Lazy-cached datasets in memory for fast API responses
_DATASET_CACHE: Dict[str, pd.DataFrame] = {}


def _get_dataset(cohort: str) -> pd.DataFrame:
    key = cohort.lower().strip()
    if key not in ("test", "train"):
        raise HTTPException(status_code=400, detail="cohort must be 'test' or 'train'")
    if not _DATASET_CACHE:
        train_df, test_df, _ = prep.load_raw_data(data_dir="data", subset="FD001")
        _DATASET_CACHE["train"] = train_df
        _DATASET_CACHE["test"] = test_df
    return _DATASET_CACHE[key]


class ParameterPredictRequest(BaseModel):
    params: Dict[str, float] = Field(..., description="Dictionary containing cycle, setting_1..3, and sensor_1..21")
    model_name: str = Field(default="XGBoost", description="'XGBoost' or 'Random Forest'")
    confidence_level: float = Field(default=0.90, ge=0.50, le=0.99)
    use_tuned: bool = Field(default=False)


class SequencePredictRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., description="List of >=30 operational cycle dictionaries")
    model_name: str = Field(default="XGBoost")
    confidence_level: float = Field(default=0.90, ge=0.50, le=0.99)
    use_tuned: bool = Field(default=False)


class TuneRequest(BaseModel):
    n_iter: int = Field(default=8, ge=4, le=30)
    cv_folds: int = Field(default=3, ge=2, le=5)


@app.get("/health")
def health_check():
    """Health check and loaded model status."""
    predictor = get_predictor()
    return {
        "status": "online",
        "dataset": "NASA C-MAPSS FD001",
        "recommended_model": predictor.metrics.get("recommended_model", "XGBoost") if predictor.metrics else "XGBoost",
        "has_tuned_models": predictor.has_tuned_models(),
        "conformal_calibrated": predictor.uncertainty_calibration is not None,
        "shap_available": xai.SHAP_AVAILABLE
    }


@app.post("/predict/parameters")
def predict_from_parameters(req: ParameterPredictRequest):
    """Synthesizes a 30-cycle window from manual parameters and returns RUL, uncertainty, comparison, and deviations."""
    try:
        predictor = get_predictor()
        res = predictor.predict_from_parameters(
            req.params,
            model_name=req.model_name,
            confidence_level=req.confidence_level,
            use_tuned=req.use_tuned
        )
        comp = predictor.compare_models(res["input_window"], use_tuned=req.use_tuned)
        return {
            "predicted_rul": res["predicted_rul"],
            "model_used": res["model_used"],
            "health_info": res["health_info"],
            "uncertainty": res["uncertainty"],
            "current_cycle": res["current_cycle"],
            "deviations": res["deviations"],
            "comparison": comp
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/sequence")
def predict_from_sequence(req: SequencePredictRequest):
    """Runs RUL prediction, conformal uncertainty, and head-to-head comparison on a >=30-cycle sequence."""
    try:
        predictor = get_predictor()
        df_seq = pd.DataFrame(req.records)
        res = predictor.predict_single(
            df_seq,
            model_name=req.model_name,
            confidence_level=req.confidence_level,
            use_tuned=req.use_tuned
        )
        comp = predictor.compare_models(df_seq, use_tuned=req.use_tuned)
        return {
            "predicted_rul": res["predicted_rul"],
            "model_used": res["model_used"],
            "health_info": res["health_info"],
            "uncertainty": res["uncertainty"],
            "current_cycle": res["current_cycle"],
            "deviations": res["deviations"],
            "comparison": comp
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/fleet/{cohort}")
def get_fleet_predictions(
    cohort: str,
    model_name: str = Query(default="XGBoost")
):
    """Returns ranked fleet health predictions for all 100 engines in 'test' or 'train'."""
    try:
        predictor = get_predictor()
        df = _get_dataset(cohort)
        fleet_df = predictor.get_fleet_predictions(df, model_name=model_name)
        return {
            "cohort": cohort,
            "engine_count": int(len(fleet_df)),
            "records": fleet_df.to_dict(orient="records")
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/explain/{cohort}/{engine_id}")
def explain_engine_prediction(
    cohort: str,
    engine_id: int,
    model_name: str = Query(default="XGBoost"),
    use_tuned: bool = Query(default=False),
    top_n: int = Query(default=10, ge=1, le=87)
):
    """Computes local SHAP explanation for a specific engine's latest 30-cycle window."""
    if not xai.SHAP_AVAILABLE:
        raise HTTPException(status_code=503, detail="SHAP library is not installed.")
    try:
        predictor = get_predictor()
        df = _get_dataset(cohort)
        e_df = df[df["engine_id"] == engine_id].sort_values("cycle")
        if len(e_df) < 30:
            raise HTTPException(status_code=404, detail=f"Engine {engine_id} not found or has <30 cycles.")

        feature_names = (
            predictor.feature_config.get("feature_names", prep.FEATURE_NAMES)
            if predictor.feature_config else prep.FEATURE_NAMES
        )
        X_single = prep.extract_single_engine_window(e_df.tail(30), window_size=30)[feature_names]
        model, canonical_name = predictor.get_model(model_name, use_tuned=use_tuned)
        local_res = xai.compute_local_shap(model, X_single, feature_names=feature_names)

        return {
            "engine_id": engine_id,
            "cohort": cohort,
            "model_used": canonical_name,
            "base_value": local_res["base_value"],
            "predicted_rul": local_res["predicted_rul"],
            "top_contributions": local_res["contributions"].head(top_n).to_dict(orient="records")
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models/metrics")
def get_model_metrics():
    """Returns baseline metrics, tuning results, and conformal uncertainty calibration."""
    predictor = get_predictor()
    return {
        "baseline_metrics": predictor.metrics,
        "tuning_results": hpt.load_tuning_results("models"),
        "uncertainty_calibration": predictor.uncertainty_calibration
    }


@app.post("/models/tune")
def trigger_hyperparameter_tuning(req: TuneRequest):
    """Runs RandomizedSearchCV hyperparameter tuning and recalibrates conformal uncertainty."""
    try:
        res = hpt.run_hyperparameter_tuning(
            data_dir="data",
            models_dir="models",
            n_iter=req.n_iter,
            cv_folds=req.cv_folds
        )
        unc.calibrate_conformal_uncertainty(data_dir="data", models_dir="models", use_tuned=False)
        # Reload singleton predictor artifacts
        predictor = get_predictor()
        predictor.load_artifacts()
        return {"status": "completed", "tuning_results": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
