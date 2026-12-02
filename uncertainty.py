"""
AeroGuard - RUL Uncertainty Estimation via Split Conformal Prediction
Computes statistically calibrated prediction intervals (90% and 95%) around point RUL
estimates using held-out calibration engines (strictly separated from training and
official NASA test data to prevent data leakage).
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

import preprocessing as prep

MODELS_DIR = Path('models')
DATA_DIR = Path('data')

RUL_CAP = 125.0


def _conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """
    Computes finite-sample adjusted split conformal quantile:
    q = quantile_{ceil((n + 1) * (1 - alpha)) / n}(|y - y_hat|).
    """
    n = len(residuals)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(residuals, level, method='higher'))


def _assign_rul_regime(pred_rul: float) -> str:
    if pred_rul <= 30.0:
        return 'low_rul'
    elif pred_rul <= 75.0:
        return 'mid_rul'
    return 'high_rul'


def calibrate_conformal_uncertainty(
    data_dir: str = 'data',
    models_dir: str = 'models',
    rul_cap: int = 125,
    window_size: int = 30,
    random_seed: int = 42,
    use_tuned: bool = False
) -> Dict[str, Any]:
    """
    Calibrates split conformal prediction intervals for both Random Forest and XGBoost.
    Splits the 20 held-out validation engines (unseen during training) at engine level into:
      - 10 Calibration Engines: used to compute conformal residual quantiles (q_90, q_95)
      - 10 Evaluation Engines: used to verify out-of-sample empirical coverage
    Official NASA test data is NEVER used for calibration.
    """
    models_path = Path(models_dir)
    with open(models_path / 'feature_config.json', 'r') as f:
        cfg = json.load(f)

    val_engines = np.sort(np.array(cfg['val_engines']))
    feature_names = cfg['feature_names']

    rng = np.random.default_rng(random_seed)
    cal_engines = np.sort(rng.choice(val_engines, size=len(val_engines) // 2, replace=False))
    eval_engines = np.sort(np.setdiff1d(val_engines, cal_engines))

    train_df, _, _ = prep.load_raw_data(data_dir=data_dir, subset='FD001')
    train_df = prep.compute_training_rul(train_df, rul_cap=rul_cap)

    cal_df = train_df[train_df['engine_id'].isin(cal_engines)].copy()
    eval_df = train_df[train_df['engine_id'].isin(eval_engines)].copy()

    X_cal = prep.extract_window_features(cal_df, window_size=window_size)[feature_names]
    y_cal = cal_df['rul'].values

    X_eval = prep.extract_window_features(eval_df, window_size=window_size)[feature_names]
    y_eval = eval_df['rul'].values

    rf_file = 'random_forest_tuned.pkl' if (use_tuned and (models_path / 'random_forest_tuned.pkl').exists()) else 'random_forest.pkl'
    xgb_file = 'xgboost_tuned.pkl' if (use_tuned and (models_path / 'xgboost_tuned.pkl').exists()) else 'xgboost.pkl'

    models = {
        'random_forest': joblib.load(models_path / rf_file),
        'xgboost': joblib.load(models_path / xgb_file)
    }

    calibration_payload = {
        'method': 'Split Conformal Prediction (Engine-Stratified & Regime-Aware)',
        'random_seed': int(random_seed),
        'rul_cap': int(rul_cap),
        'calibration_engines': [int(e) for e in cal_engines],
        'coverage_eval_engines': [int(e) for e in eval_engines],
        'calibration_samples': int(len(y_cal)),
        'coverage_eval_samples': int(len(y_eval)),
        'test_set_used': False,
        'models': {}
    }

    for model_key, model in models.items():
        cal_preds = np.clip(model.predict(X_cal), 0.0, float(rul_cap))
        cal_residuals = np.abs(y_cal - cal_preds)

        # Global conformal quantiles
        q90_global = _conformal_quantile(cal_residuals, alpha=0.10)
        q95_global = _conformal_quantile(cal_residuals, alpha=0.05)

        # Regime-stratified conformal quantiles (with global fallback if bin < 50 samples)
        regime_quantiles = {}
        for regime_name, low_b, high_b in [('low_rul', -1.0, 30.0), ('mid_rul', 30.0, 75.0), ('high_rul', 75.0, 999.0)]:
            mask = (cal_preds > low_b) & (cal_preds <= high_b)
            bin_res = cal_residuals[mask]
            if len(bin_res) >= 50:
                q90_bin = _conformal_quantile(bin_res, alpha=0.10)
                q95_bin = _conformal_quantile(bin_res, alpha=0.05)
            else:
                q90_bin = q90_global
                q95_bin = q95_global
            regime_quantiles[regime_name] = {
                'q90': round(q90_bin, 3),
                'q95': round(q95_bin, 3),
                'n_cal': int(len(bin_res))
            }

        # Verify empirical coverage on strictly separate eval_engines
        eval_preds = np.clip(model.predict(X_eval), 0.0, float(rul_cap))
        cov_90_hits = []
        cov_95_hits = []
        widths_90 = []
        widths_95 = []

        for y_true_i, y_hat_i in zip(y_eval, eval_preds):
            regime = _assign_rul_regime(float(y_hat_i))
            q90 = regime_quantiles[regime]['q90']
            q95 = regime_quantiles[regime]['q95']

            lo90 = max(0.0, float(y_hat_i) - q90)
            hi90 = min(float(rul_cap), float(y_hat_i) + q90)
            cov_90_hits.append(lo90 <= y_true_i <= hi90)
            widths_90.append(hi90 - lo90)

            lo95 = max(0.0, float(y_hat_i) - q95)
            hi95 = min(float(rul_cap), float(y_hat_i) + q95)
            cov_95_hits.append(lo95 <= y_true_i <= hi95)
            widths_95.append(hi95 - lo95)

        calibration_payload['models'][model_key] = {
            'global_quantiles': {
                'q90': round(q90_global, 3),
                'q95': round(q95_global, 3)
            },
            'regime_quantiles': regime_quantiles,
            'empirical_evaluation': {
                'coverage_90_pct': round(float(np.mean(cov_90_hits)) * 100.0, 2),
                'coverage_95_pct': round(float(np.mean(cov_95_hits)) * 100.0, 2),
                'mean_width_90_cycles': round(float(np.mean(widths_90)), 2),
                'mean_width_95_cycles': round(float(np.mean(widths_95)), 2)
            }
        }

    out_path = models_path / 'uncertainty_calibration.json'
    with open(out_path, 'w') as f:
        json.dump(calibration_payload, f, indent=2)

    return calibration_payload


def load_uncertainty_calibration(models_dir: str = 'models') -> Optional[Dict[str, Any]]:
    """Loads saved conformal uncertainty calibration data."""
    path = Path(models_dir) / 'uncertainty_calibration.json'
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None


def compute_prediction_interval(
    predicted_rul: float,
    model_name: str,
    confidence_level: float = 0.90,
    calibration_data: Optional[Dict[str, Any]] = None,
    rul_cap: float = 125.0
) -> Dict[str, Any]:
    """
    Computes non-negative, RUL-capped conformal prediction interval around predicted_rul.
    Returns predicted_rul, lower_bound, upper_bound, uncertainty_range, confidence_level,
    and a qualitative uncertainty interpretation.
    """
    pred_clipped = float(np.clip(predicted_rul, 0.0, rul_cap))
    model_key = 'xgboost' if 'xgb' in model_name.lower() else 'random_forest'
    conf_pct = int(round(confidence_level * 100))
    q_key = 'q95' if conf_pct >= 95 else 'q90'

    if calibration_data and model_key in calibration_data.get('models', {}):
        m_cal = calibration_data['models'][model_key]
        regime = _assign_rul_regime(pred_clipped)
        regime_info = m_cal.get('regime_quantiles', {}).get(regime, {})
        half_width = float(regime_info.get(q_key, m_cal['global_quantiles'][q_key]))
        emp_cov = m_cal.get('empirical_evaluation', {}).get(f'coverage_{conf_pct}_pct', None)
        calibrated = True
    else:
        # Safe fallback if calibration file has not been generated yet
        half_width = 22.0 if conf_pct >= 95 else 16.0
        emp_cov = None
        calibrated = False

    lower_bound = max(0.0, pred_clipped - half_width)
    upper_bound = min(rul_cap, pred_clipped + half_width)
    # Guarantee ordering invariants
    lower_bound = min(lower_bound, pred_clipped)
    upper_bound = max(upper_bound, pred_clipped)

    uncertainty_range = upper_bound - lower_bound

    if uncertainty_range <= 18.0:
        interpretation = "Narrow interval: relatively lower prediction uncertainty."
        uncertainty_level = "Low Uncertainty"
    elif uncertainty_range <= 34.0:
        interpretation = "Moderate interval: typical degradation-regime uncertainty."
        uncertainty_level = "Moderate Uncertainty"
    else:
        interpretation = "Wide interval: relatively higher prediction uncertainty."
        uncertainty_level = "High Uncertainty"

    return {
        'predicted_rul': round(pred_clipped, 1),
        'lower_bound': round(lower_bound, 1),
        'upper_bound': round(upper_bound, 1),
        'uncertainty_range': round(uncertainty_range, 1),
        'half_width': round(half_width, 1),
        'confidence_level': conf_pct,
        'empirical_coverage_pct': emp_cov,
        'calibrated': calibrated,
        'uncertainty_level': uncertainty_level,
        'interpretation': interpretation
    }


if __name__ == '__main__':
    res = calibrate_conformal_uncertainty()
    print("Conformal Uncertainty Calibration Complete:")
    print(json.dumps(res['models'], indent=2))
