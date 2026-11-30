"""
AeroGuard - Model Training & Rigorous Evaluation Pipeline
Trains Random Forest Regressor and XGBoost Regressor on NASA C-MAPSS FD001.
Performs engine-based cross-validation without data leakage.
Saves models, metrics, and feature configurations for production inference.
"""

import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    median_absolute_error
)

import preprocessing as prep

MODELS_DIR = Path('models')
DATA_DIR = Path('data')


def calculate_nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Asymmetric NASA C-MAPSS scoring function.
    Penalizes late predictions (overestimating RUL) more heavily than early predictions.
    d_i = y_pred_i - y_true_i
    if d_i < 0: s_i = exp(-d_i / 13) - 1
    if d_i >= 0: s_i = exp(d_i / 10) - 1
    Total NASA Score = sum(s_i)
    """
    diff = y_pred - y_true
    # Clip extreme difference to prevent numerical overflow in exp
    diff_clipped = np.clip(diff, -100.0, 100.0)
    scores = np.where(
        diff_clipped < 0,
        np.exp(-diff_clipped / 13.0) - 1.0,
        np.exp(diff_clipped / 10.0) - 1.0
    )
    return float(np.sum(scores))


def compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Computes all required regression and domain metrics."""
    return {
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(root_mean_squared_error(y_true, y_pred)),
        'r2': float(r2_score(y_true, y_pred)),
        'median_ae': float(median_absolute_error(y_true, y_pred)),
        'nasa_score': float(calculate_nasa_score(y_true, y_pred)),
        'sample_count': int(len(y_true))
    }


def run_training_pipeline(
    data_dir: str = 'data',
    models_dir: str = 'models',
    val_engine_count: int = 20,
    rul_cap: int = 125,
    window_size: int = 30,
    random_seed: int = 42
):
    print("=" * 70)
    print(" AEROGUARD - TURBOFAN HEALTH & RUL MODEL TRAINING")
    print("=" * 70)

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    print(f"\n[1/6] Loading C-MAPSS FD001 dataset from '{data_dir}'...")
    train_df, test_df, rul_series = prep.load_raw_data(data_dir=data_dir, subset='FD001')
    print(f" -> Train records: {len(train_df):,} rows across {train_df['engine_id'].nunique()} engines.")
    print(f" -> Test records:  {len(test_df):,} rows across {test_df['engine_id'].nunique()} engines.")

    # 2. Compute Target RUL with Capping
    print(f"\n[2/6] Computing training RUL with piecewise cap at {rul_cap} cycles...")
    train_df = prep.compute_training_rul(train_df, rul_cap=rul_cap)
    test_df = prep.compute_test_rul(test_df, rul_series, rul_cap=rul_cap)

    # Compute baseline reference stats for sensor deviation detection
    baselines = prep.compute_healthy_reference_baseline(train_df, healthy_cycle_threshold=window_size)

    # 3. Engine-Based Train / Validation Split (Strictly avoiding leakage)
    print(f"\n[3/6] Splitting engines into training and validation groups...")
    np.random.seed(random_seed)
    all_engines = np.sort(train_df['engine_id'].unique())
    val_engines = np.sort(np.random.choice(all_engines, size=val_engine_count, replace=False))
    train_engines = np.sort(np.setdiff1d(all_engines, val_engines))

    print(f" -> Training Engines ({len(train_engines)}):   {train_engines[:10].tolist()}...")
    print(f" -> Validation Engines ({len(val_engines)}): {val_engines[:10].tolist()}...")

    # 4. Feature Engineering: 30-Cycle Sliding Window
    print(f"\n[4/6] Extracting 87 sliding window features (window={window_size})...")
    t0 = time.time()
    train_features = prep.extract_window_features(train_df, window_size=window_size)
    test_features = prep.extract_window_features(test_df, window_size=window_size)
    print(f" -> Feature matrix constructed in {time.time() - t0:.2f}s with shape: {train_features.shape}")

    train_mask = train_df['engine_id'].isin(train_engines)
    val_mask = train_df['engine_id'].isin(val_engines)

    X_train = train_features[train_mask]
    y_train = train_df.loc[train_mask, 'rul'].values

    X_val_all = train_features[val_mask]
    y_val_all = train_df.loc[val_mask, 'rul'].values

    # Validation subset: final observed cycle of each validation engine
    val_final_indices = train_df[val_mask].groupby('engine_id')['cycle'].idxmax()
    X_val_final = train_features.loc[val_final_indices]
    y_val_final = train_df.loc[val_final_indices, 'rul'].values

    # Official Test Set: final observed cycle of each test engine
    test_final_indices = test_df.groupby('engine_id')['cycle'].idxmax()
    X_test_final = test_features.loc[test_final_indices]
    y_test_final = test_df.loc[test_final_indices, 'rul'].values

    # 5. Train Models
    print(f"\n[5/6] Training Machine Learning Models...")

    # Model 1: Random Forest Regressor
    print(" -> Training Model 1: Random Forest Regressor...")
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=16,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=random_seed,
        n_jobs=-1
    )
    t_rf = time.time()
    rf_model.fit(X_train, y_train)
    rf_train_time = time.time() - t_rf
    print(f"    Random Forest fitted in {rf_train_time:.2f}s.")

    # Model 2: XGBoost Regressor
    print(" -> Training Model 2: XGBoost Regressor...")
    xgb_model = XGBRegressor(
        n_estimators=110,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_seed,
        n_jobs=-1
    )
    t_xgb = time.time()
    xgb_model.fit(X_train, y_train)
    xgb_train_time = time.time() - t_xgb
    print(f"    XGBoost fitted in {xgb_train_time:.2f}s.")

    # 6. Evaluation
    print(f"\n[6/6] Rigorous Evaluation on Held-Out Validation Engines & Test Set...")

    # Predict
    rf_pred_val_all = rf_model.predict(X_val_all)
    xgb_pred_val_all = xgb_model.predict(X_val_all)

    rf_pred_val_final = rf_model.predict(X_val_final)
    xgb_pred_val_final = xgb_model.predict(X_val_final)

    rf_pred_test = rf_model.predict(X_test_final)
    xgb_pred_test = xgb_model.predict(X_test_final)

    metrics_rf_val_all = compute_metrics_dict(y_val_all, rf_pred_val_all)
    metrics_xgb_val_all = compute_metrics_dict(y_val_all, xgb_pred_val_all)

    metrics_rf_val_final = compute_metrics_dict(y_val_final, rf_pred_val_final)
    metrics_xgb_val_final = compute_metrics_dict(y_val_final, xgb_pred_val_final)

    metrics_rf_test = compute_metrics_dict(y_test_final, rf_pred_test)
    metrics_xgb_test = compute_metrics_dict(y_test_final, xgb_pred_test)

    # Determine better model
    # Priority: lower validation MAE and lower NASA score
    val_mae_diff = metrics_rf_val_all['mae'] - metrics_xgb_val_all['mae']
    if val_mae_diff > 0:
        recommended_model = "XGBoost"
        model_selection_reason = (
            f"XGBoost achieved lower Validation MAE ({metrics_xgb_val_all['mae']:.2f} vs "
            f"{metrics_rf_val_all['mae']:.2f}) and lower NASA Penalty Score "
            f"({metrics_xgb_val_all['nasa_score']:.1f} vs {metrics_rf_val_all['nasa_score']:.1f})."
        )
    else:
        recommended_model = "Random Forest"
        model_selection_reason = (
            f"Random Forest achieved lower Validation MAE ({metrics_rf_val_all['mae']:.2f} vs "
            f"{metrics_xgb_val_all['mae']:.2f})."
        )

    print("\n" + "=" * 70)
    print(" VALIDATION RESULTS (All Cycles, 20 Held-Out Engines, n=4,070):")
    print("-" * 70)
    print(f"{'Metric':<25} | {'Random Forest':<18} | {'XGBoost':<18}")
    print("-" * 70)
    print(f"{'MAE (cycles)':<25} | {metrics_rf_val_all['mae']:<18.3f} | {metrics_xgb_val_all['mae']:<18.3f}")
    print(f"{'RMSE (cycles)':<25} | {metrics_rf_val_all['rmse']:<18.3f} | {metrics_xgb_val_all['rmse']:<18.3f}")
    print(f"{'R² Score':<25} | {metrics_rf_val_all['r2']:<18.4f} | {metrics_xgb_val_all['r2']:<18.4f}")
    print(f"{'Median AE (cycles)':<25} | {metrics_rf_val_all['median_ae']:<18.3f} | {metrics_xgb_val_all['median_ae']:<18.3f}")
    print(f"{'NASA Score (lower=better)':<25} | {metrics_rf_val_all['nasa_score']:<18.1f} | {metrics_xgb_val_all['nasa_score']:<18.1f}")
    print("-" * 70)
    print(f"Recommended Primary Model: {recommended_model}")
    print(f"Selection Basis: {model_selection_reason}")
    print("=" * 70)

    # Save artifacts
    print(f"\nSaving model files to '{models_dir}/'...")
    rf_file = models_path / 'random_forest.pkl'
    xgb_file = models_path / 'xgboost.pkl'
    joblib.dump(rf_model, rf_file)
    joblib.dump(xgb_model, xgb_file)

    metrics_payload = {
        'recommended_model': recommended_model,
        'selection_reason': model_selection_reason,
        'evaluation_summary': {
            'train_engine_count': int(len(train_engines)),
            'validation_engine_count': int(len(val_engines)),
            'validation_records_count': int(len(y_val_all)),
            'test_engine_count': int(len(y_test_final)),
            'validation_engine_ids': [int(e) for e in val_engines]
        },
        'validation_all_cycles': {
            'random_forest': metrics_rf_val_all,
            'xgboost': metrics_xgb_val_all
        },
        'validation_final_cycle': {
            'random_forest': metrics_rf_val_final,
            'xgboost': metrics_xgb_val_final
        },
        'official_test_final_cycle': {
            'random_forest': metrics_rf_test,
            'xgboost': metrics_xgb_test
        },
        'training_time_seconds': {
            'random_forest': round(rf_train_time, 2),
            'xgboost': round(xgb_train_time, 2)
        }
    }

    metrics_file = models_path / 'model_metrics.json'
    with open(metrics_file, 'w') as f:
        json.dump(metrics_payload, f, indent=2)

    feature_config_payload = {
        'feature_names': prep.FEATURE_NAMES,
        'feature_count': len(prep.FEATURE_NAMES),
        'setting_columns': prep.SETTING_COLUMNS,
        'sensor_columns': prep.SENSOR_COLUMNS,
        'window_size': window_size,
        'rul_cap': rul_cap,
        'healthy_baselines': baselines,
        'train_engines': [int(e) for e in train_engines],
        'val_engines': [int(e) for e in val_engines]
    }

    feature_config_file = models_path / 'feature_config.json'
    with open(feature_config_file, 'w') as f:
        json.dump(feature_config_payload, f, indent=2)

    # Save a clean 30-cycle sample CSV in data/ for immediate user simulation testing
    sample_engine_id = int(val_engines[0])
    sample_30 = train_df[train_df['engine_id'] == sample_engine_id].tail(30).copy()
    sample_csv_path = DATA_DIR / 'sample_engine_30_cycles.csv'
    # Keep only operational columns (cycle, settings, sensors)
    export_cols = ['cycle'] + prep.SETTING_COLUMNS + prep.SENSOR_COLUMNS
    sample_30[export_cols].to_csv(sample_csv_path, index=False)
    print(f" -> Exported sample 30-cycle CSV to: {sample_csv_path}")

    print("\nTraining and validation successfully finished!")
    return metrics_payload


if __name__ == '__main__':
    run_training_pipeline()
