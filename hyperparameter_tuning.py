"""
AeroGuard - Automated Hyperparameter Tuning Pipeline
Uses RandomizedSearchCV with engine-grouped GroupKFold cross-validation
exclusively on the 80 training engines to prevent temporal/engine data leakage.
Evaluates tuned models against baseline models on the 20 held-out validation engines.
Official NASA test data is strictly isolated from tuning and model selection.
"""

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from xgboost import XGBRegressor

import preprocessing as prep
from train import compute_metrics_dict

MODELS_DIR = Path('models')
DATA_DIR = Path('data')

RF_PARAM_DISTRIBUTIONS = {
    'n_estimators': [60, 80, 100, 120, 150],
    'max_depth': [10, 14, 16, 20, None],
    'min_samples_split': [2, 4, 6, 10],
    'min_samples_leaf': [1, 2, 4, 6],
    'max_features': ['sqrt', 0.2, 0.35]
}

XGB_PARAM_DISTRIBUTIONS = {
    'n_estimators': [80, 110, 150, 200, 250],
    'max_depth': [3, 4, 5, 6, 7],
    'learning_rate': [0.03, 0.05, 0.08, 0.10, 0.15],
    'subsample': [0.70, 0.80, 0.85, 0.90, 1.0],
    'colsample_bytree': [0.60, 0.75, 0.85, 1.0],
    'min_child_weight': [1, 3, 5, 7],
    'reg_alpha': [0.0, 0.05, 0.1, 0.5, 1.0],
    'reg_lambda': [0.5, 1.0, 2.0, 5.0]
}


def _json_safe_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Converts numpy scalar types to standard Python types for JSON serialization."""
    clean = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[k] = float(v)
        else:
            clean[k] = v
    return clean


def run_hyperparameter_tuning(
    data_dir: str = 'data',
    models_dir: str = 'models',
    n_iter: int = 8,
    cv_folds: int = 3,
    val_engine_count: int = 20,
    rul_cap: int = 125,
    window_size: int = 30,
    random_seed: int = 42,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> Dict[str, Any]:
    """
    Runs RandomizedSearchCV with engine-wise GroupKFold CV on the 80 training engines.
    Compares tuned models against baseline models on the 20 held-out validation engines.
    Saves tuned models and results to models/.
    """
    def _notify(msg: str, pct: float):
        if progress_callback is not None:
            progress_callback(msg, pct)
        else:
            print(msg)

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    _notify("Loading NASA C-MAPSS FD001 dataset and feature configuration...", 0.05)
    train_df, test_df, rul_series = prep.load_raw_data(data_dir=data_dir, subset='FD001')
    train_df = prep.compute_training_rul(train_df, rul_cap=rul_cap)
    test_df = prep.compute_test_rul(test_df, rul_series, rul_cap=rul_cap)

    # Preserve exact same engine-level split as baseline training
    config_file = models_path / 'feature_config.json'
    if config_file.exists():
        with open(config_file, 'r') as f:
            cfg = json.load(f)
        train_engines = np.array(cfg['train_engines'])
        val_engines = np.array(cfg['val_engines'])
    else:
        rng = np.random.default_rng(random_seed)
        all_engines = np.sort(train_df['engine_id'].unique())
        val_engines = np.sort(rng.choice(all_engines, size=val_engine_count, replace=False))
        train_engines = np.sort(np.setdiff1d(all_engines, val_engines))

    _notify("Extracting 87 sliding-window features (zero cross-engine leakage)...", 0.15)
    train_features = prep.extract_window_features(train_df, window_size=window_size)
    test_features = prep.extract_window_features(test_df, window_size=window_size)

    train_mask = train_df['engine_id'].isin(train_engines)
    val_mask = train_df['engine_id'].isin(val_engines)

    X_train = train_features[train_mask]
    y_train = train_df.loc[train_mask, 'rul'].values
    train_groups = train_df.loc[train_mask, 'engine_id'].values

    X_val_all = train_features[val_mask]
    y_val_all = train_df.loc[val_mask, 'rul'].values

    val_final_indices = train_df[val_mask].groupby('engine_id')['cycle'].idxmax()
    X_val_final = train_features.loc[val_final_indices]
    y_val_final = train_df.loc[val_final_indices, 'rul'].values

    # Official test set (held strictly separate for final reporting only)
    test_final_indices = test_df.groupby('engine_id')['cycle'].idxmax()
    X_test_final = test_features.loc[test_final_indices]
    y_test_final = test_df.loc[test_final_indices, 'rul'].values

    gkf = GroupKFold(n_splits=cv_folds)

    # 1. Tune Random Forest Regressor
    _notify(f"Tuning Random Forest ({n_iter} iterations x {cv_folds}-fold engine-grouped CV)...", 0.25)
    rf_base = RandomForestRegressor(random_state=random_seed, n_jobs=-1)
    rf_search = RandomizedSearchCV(
        estimator=rf_base,
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring='neg_mean_absolute_error',
        cv=gkf,
        random_state=random_seed,
        n_jobs=1,  # RandomForest itself uses n_jobs=-1 internally
        verbose=0
    )
    t0 = time.time()
    rf_search.fit(X_train, y_train, groups=train_groups)
    rf_tune_time = time.time() - t0
    best_rf = rf_search.best_estimator_

    # 2. Tune XGBoost Regressor
    _notify(f"Tuning XGBoost ({n_iter} iterations x {cv_folds}-fold engine-grouped CV)...", 0.60)
    xgb_base = XGBRegressor(random_state=random_seed, n_jobs=-1)
    xgb_search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=XGB_PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring='neg_mean_absolute_error',
        cv=gkf,
        random_state=random_seed,
        n_jobs=1,  # XGBoost itself uses n_jobs=-1 internally
        verbose=0
    )
    t1 = time.time()
    xgb_search.fit(X_train, y_train, groups=train_groups)
    xgb_tune_time = time.time() - t1
    best_xgb = xgb_search.best_estimator_

    # 3. Evaluate on 20 Held-Out Validation Engines & Official Test Set
    _notify("Evaluating tuned models on held-out validation engines...", 0.85)
    rf_val_all_metrics = compute_metrics_dict(y_val_all, best_rf.predict(X_val_all))
    xgb_val_all_metrics = compute_metrics_dict(y_val_all, best_xgb.predict(X_val_all))

    rf_val_final_metrics = compute_metrics_dict(y_val_final, best_rf.predict(X_val_final))
    xgb_val_final_metrics = compute_metrics_dict(y_val_final, best_xgb.predict(X_val_final))

    rf_test_metrics = compute_metrics_dict(y_test_final, best_rf.predict(X_test_final))
    xgb_test_metrics = compute_metrics_dict(y_test_final, best_xgb.predict(X_test_final))

    # Load baseline metrics for comparison
    baseline_metrics = {}
    metrics_file = models_path / 'model_metrics.json'
    if metrics_file.exists():
        with open(metrics_file, 'r') as f:
            baseline_metrics = json.load(f)

    # Save tuned models
    joblib.dump(best_rf, models_path / 'random_forest_tuned.pkl')
    joblib.dump(best_xgb, models_path / 'xgboost_tuned.pkl')

    results_payload = {
        'search_config': {
            'method': 'RandomizedSearchCV',
            'cv_strategy': f'GroupKFold (n_splits={cv_folds}, grouped by engine_id)',
            'scoring': 'neg_mean_absolute_error',
            'n_iter': int(n_iter),
            'random_seed': int(random_seed),
            'train_engine_count': int(len(train_engines)),
            'val_engine_count': int(len(val_engines)),
            'test_used_for_tuning': False
        },
        'random_forest': {
            'best_params': _json_safe_params(rf_search.best_params_),
            'best_cv_mae': float(-rf_search.best_score_),
            'tuning_time_seconds': round(rf_tune_time, 2),
            'validation_all_cycles': rf_val_all_metrics,
            'validation_final_cycle': rf_val_final_metrics,
            'official_test_final_cycle': rf_test_metrics
        },
        'xgboost': {
            'best_params': _json_safe_params(xgb_search.best_params_),
            'best_cv_mae': float(-xgb_search.best_score_),
            'tuning_time_seconds': round(xgb_tune_time, 2),
            'validation_all_cycles': xgb_val_all_metrics,
            'validation_final_cycle': xgb_val_final_metrics,
            'official_test_final_cycle': xgb_test_metrics
        },
        'baseline_comparison': {
            'validation_all_cycles': baseline_metrics.get('validation_all_cycles', {}),
            'official_test_final_cycle': baseline_metrics.get('official_test_final_cycle', {})
        }
    }

    with open(models_path / 'tuning_results.json', 'w') as f:
        json.dump(results_payload, f, indent=2)

    _notify("Hyperparameter tuning completed and saved!", 1.0)
    return results_payload


def load_tuning_results(models_dir: str = 'models') -> Optional[Dict[str, Any]]:
    """Loads saved tuning results if available."""
    path = Path(models_dir) / 'tuning_results.json'
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None


if __name__ == '__main__':
    res = run_hyperparameter_tuning()
    print("\n--- TUNING SUMMARY ---")
    print("RF Best Params:", res['random_forest']['best_params'])
    print("RF Best CV MAE:", round(res['random_forest']['best_cv_mae'], 3))
    print("RF Val MAE:", round(res['random_forest']['validation_all_cycles']['mae'], 3))
    print("XGB Best Params:", res['xgboost']['best_params'])
    print("XGB Best CV MAE:", round(res['xgboost']['best_cv_mae'], 3))
    print("XGB Val MAE:", round(res['xgboost']['validation_all_cycles']['mae'], 3))
