"""
AeroGuard - Data Preprocessing & 30-Cycle Sliding Window Feature Engineering
NASA C-MAPSS Turbofan Engine Degradation Dataset (FD001)
"""

import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd

# Core Column Definitions
RAW_COLUMNS = [
    'engine_id', 'cycle',
    'setting_1', 'setting_2', 'setting_3'
] + [f'sensor_{i}' for i in range(1, 22)]

SETTING_COLUMNS = ['setting_1', 'setting_2', 'setting_3']
SENSOR_COLUMNS = [f'sensor_{i}' for i in range(1, 22)]

# Detailed Physical Descriptions of C-MAPSS Sensors
SENSOR_METADATA = {
    'sensor_1': {'name': 'T2', 'desc': 'Total temperature at fan inlet', 'unit': '°R', 'constant': True},
    'sensor_2': {'name': 'T24', 'desc': 'Total temperature at LPC outlet', 'unit': '°R', 'constant': False},
    'sensor_3': {'name': 'T30', 'desc': 'Total temperature at HPC outlet', 'unit': '°R', 'constant': False},
    'sensor_4': {'name': 'T50', 'desc': 'Total temperature at LPT outlet', 'unit': '°R', 'constant': False},
    'sensor_5': {'name': 'P2', 'desc': 'Pressure at fan inlet', 'unit': 'psia', 'constant': True},
    'sensor_6': {'name': 'P15', 'desc': 'Total pressure in bypass duct', 'unit': 'psia', 'constant': False},
    'sensor_7': {'name': 'P30', 'desc': 'Total pressure at HPC outlet', 'unit': 'psia', 'constant': False},
    'sensor_8': {'name': 'Nf', 'desc': 'Physical fan speed', 'unit': 'rpm', 'constant': False},
    'sensor_9': {'name': 'Nc', 'desc': 'Physical core speed', 'unit': 'rpm', 'constant': False},
    'sensor_10': {'name': 'epr', 'desc': 'Engine pressure ratio (P50/P2)', 'unit': '-', 'constant': True},
    'sensor_11': {'name': 'Ps30', 'desc': 'Static pressure at HPC outlet', 'unit': 'psia', 'constant': False},
    'sensor_12': {'name': 'Phi', 'desc': 'Ratio of fuel flow to Ps30', 'unit': 'pps/psia', 'constant': False},
    'sensor_13': {'name': 'NRf', 'desc': 'Corrected fan speed', 'unit': 'rpm', 'constant': False},
    'sensor_14': {'name': 'NRc', 'desc': 'Corrected core speed', 'unit': 'rpm', 'constant': False},
    'sensor_15': {'name': 'BPR', 'desc': 'Bypass Ratio', 'unit': '-', 'constant': False},
    'sensor_16': {'name': 'farB', 'desc': 'Burner fuel-air ratio', 'unit': '-', 'constant': True},
    'sensor_17': {'name': 'htBleed', 'desc': 'Bleed Enthalpy', 'unit': '-', 'constant': False},
    'sensor_18': {'name': 'Nf_dmd', 'desc': 'Demanded fan speed', 'unit': 'rpm', 'constant': True},
    'sensor_19': {'name': 'PCNfR_dmd', 'desc': 'Demanded corrected fan speed', 'unit': 'rpm', 'constant': True},
    'sensor_20': {'name': 'W31', 'desc': 'HPT coolant bleed', 'unit': 'lbm/s', 'constant': False},
    'sensor_21': {'name': 'W32', 'desc': 'LPT coolant bleed', 'unit': 'lbm/s', 'constant': False},
}

# 87 Feature Names in Exact Canonical Order:
# 3 operational settings + 21 latest + 21 rolling means + 21 rolling stds + 21 rates of change = 87 features
FEATURE_NAMES = (
    SETTING_COLUMNS +
    [f'{s}_last' for s in SENSOR_COLUMNS] +
    [f'{s}_mean' for s in SENSOR_COLUMNS] +
    [f'{s}_std' for s in SENSOR_COLUMNS] +
    [f'{s}_roc' for s in SENSOR_COLUMNS]
)


def find_dataset_file(filename: str, local_dir: str = 'data') -> str:
    """
    Locates dataset file with fallback mechanism:
    1. Local directory ('data/...')
    2. KaggleHub local cache directory
    3. Triggers kagglehub download if network/environment allows.
    """
    # 1. Direct local check
    local_path = os.path.join(local_dir, filename)
    if os.path.exists(local_path):
        return local_path

    # Check parent or current directory
    alt_local = filename
    if os.path.exists(alt_local):
        return alt_local

    # 2. Check KaggleHub cache
    cache_base = os.path.expanduser('~/.cache/kagglehub')
    matches = glob.glob(os.path.join(cache_base, '**', filename), recursive=True)
    if matches:
        return matches[0]

    # 3. Attempt KaggleHub download
    try:
        import kagglehub
        path = kagglehub.dataset_download("behrad3d/nasa-cmaps")
        cand = glob.glob(os.path.join(path, '**', filename), recursive=True)
        if cand:
            return cand[0]
    except Exception as e:
        pass

    raise FileNotFoundError(
        f"Could not locate dataset file '{filename}'. Please place it in '{local_dir}/' "
        f"or install kagglehub to download the NASA C-MAPSS dataset."
    )


def load_raw_data(data_dir: str = 'data', subset: str = 'FD001'):
    """
    Loads train, test, and RUL files for the specified subset.
    Returns:
        train_df (pd.DataFrame), test_df (pd.DataFrame), rul_series (pd.Series)
    """
    train_path = find_dataset_file(f'train_{subset}.txt', local_dir=data_dir)
    test_path = find_dataset_file(f'test_{subset}.txt', local_dir=data_dir)
    rul_path = find_dataset_file(f'RUL_{subset}.txt', local_dir=data_dir)

    train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=RAW_COLUMNS)
    test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=RAW_COLUMNS)
    rul_df = pd.read_csv(rul_path, sep=r'\s+', header=None, names=['rul_end'])

    return train_df, test_df, rul_df['rul_end']


def compute_training_rul(train_df: pd.DataFrame, rul_cap: int = 125) -> pd.DataFrame:
    """
    Calculates Remaining Useful Life (RUL) for training engines:
    RUL = Max cycle of engine - Current cycle.
    Applies configurable RUL cap (piecewise linear degradation model).
    """
    df = train_df.copy()
    max_cycles = df.groupby('engine_id')['cycle'].max()
    df['max_cycle'] = df['engine_id'].map(max_cycles)
    df['raw_rul'] = df['max_cycle'] - df['cycle']
    df['rul'] = df['raw_rul'].clip(upper=rul_cap)
    return df


def compute_test_rul(test_df: pd.DataFrame, rul_series: pd.Series, rul_cap: int = 125) -> pd.DataFrame:
    """
    Calculates actual RUL for test engines:
    Using RUL_FD001 values representing RUL at the final observed test cycle.
    RUL(cycle) = RUL_final + (max_observed_cycle - cycle).
    """
    df = test_df.copy()
    max_cycles = df.groupby('engine_id')['cycle'].max()
    df['max_cycle'] = df['engine_id'].map(max_cycles)

    # rul_series is 0-indexed corresponding to engine_id 1..100
    engine_rul_map = {idx + 1: val for idx, val in enumerate(rul_series)}
    df['rul_final'] = df['engine_id'].map(engine_rul_map)
    df['raw_rul'] = df['rul_final'] + (df['max_cycle'] - df['cycle'])
    df['rul'] = df['raw_rul'].clip(upper=rul_cap)
    return df


def extract_window_features(df: pd.DataFrame, window_size: int = 30) -> pd.DataFrame:
    """
    Calculates 87 sliding window features across engine operational cycles:
    - 3 operational settings
    - 21 latest sensor values
    - 21 rolling means (over up to 30 cycles)
    - 21 rolling standard deviations (over up to 30 cycles)
    - 21 rates of change: (current - window_start) / (eff_window_length)
    Strictly prevents cross-engine contamination and chronological leaks.
    """
    # Ensure chronological order within each engine
    df_sorted = df.sort_values(['engine_id', 'cycle']).copy()
    grouped = df_sorted.groupby('engine_id')

    # 1. Operational settings
    settings = df_sorted[SETTING_COLUMNS].copy()

    # 2. Latest sensor values
    latest = df_sorted[SENSOR_COLUMNS].copy()
    latest.columns = [f'{col}_last' for col in SENSOR_COLUMNS]

    # 3. Rolling mean
    r_mean = grouped[SENSOR_COLUMNS].rolling(
        window=window_size, min_periods=1
    ).mean().reset_index(level=0, drop=True)
    r_mean.columns = [f'{col}_mean' for col in SENSOR_COLUMNS]

    # 4. Rolling std (ddof=0 for consistency, single period fills with 0)
    r_std = grouped[SENSOR_COLUMNS].rolling(
        window=window_size, min_periods=1
    ).std(ddof=0).fillna(0.0).reset_index(level=0, drop=True)
    r_std.columns = [f'{col}_std' for col in SENSOR_COLUMNS]

    # 5. Rate of Change over the window
    # Window start value: shifted by (window_size - 1) cycles or first cycle if cycle < window_size
    first_in_window = grouped[SENSOR_COLUMNS].shift(window_size - 1)
    first_overall = grouped[SENSOR_COLUMNS].transform('first')
    window_start = first_in_window.fillna(first_overall)

    # Effective window denominator: cycles elapsed within current window (min 1, max window_size - 1)
    eff_window = (df_sorted['cycle'] - 1).clip(upper=window_size - 1).replace(0, 1)
    roc = (df_sorted[SENSOR_COLUMNS] - window_start).div(eff_window, axis=0)
    roc.columns = [f'{col}_roc' for col in SENSOR_COLUMNS]

    # Concatenate in exact FEATURE_NAMES order
    features = pd.concat([settings, latest, r_mean, r_std, roc], axis=1)
    return features[FEATURE_NAMES]


def extract_single_engine_window(df_window: pd.DataFrame, window_size: int = 30) -> pd.DataFrame:
    """
    Extracts the 87 canonical features from a single 30-cycle operational sequence.
    Expects df_window to contain at least `window_size` consecutive cycles.
    """
    if len(df_window) < window_size:
        raise ValueError(
            f"Input sequence contains {len(df_window)} cycles. "
            f"A complete {window_size}-cycle operational history is required for valid feature extraction."
        )

    # Take the last window_size cycles and sort chronologically
    df_recent = df_window.tail(window_size).copy()
    if 'cycle' in df_recent.columns:
        df_recent = df_recent.sort_values('cycle')

    row_data = {}

    # 1. Operational settings (from latest cycle)
    for s in SETTING_COLUMNS:
        row_data[s] = float(df_recent[s].iloc[-1])

    # 2. Latest sensor values
    for col in SENSOR_COLUMNS:
        row_data[f'{col}_last'] = float(df_recent[col].iloc[-1])

    # 3. Rolling mean
    for col in SENSOR_COLUMNS:
        row_data[f'{col}_mean'] = float(df_recent[col].mean())

    # 4. Rolling std
    for col in SENSOR_COLUMNS:
        val_std = float(df_recent[col].std(ddof=0))
        row_data[f'{col}_std'] = 0.0 if np.isnan(val_std) else val_std

    # 5. Rate of change (delta per cycle across the 30-cycle window)
    denom = max(1.0, float(len(df_recent) - 1))
    for col in SENSOR_COLUMNS:
        start_val = float(df_recent[col].iloc[0])
        end_val = float(df_recent[col].iloc[-1])
        row_data[f'{col}_roc'] = (end_val - start_val) / denom

    features_df = pd.DataFrame([row_data])[FEATURE_NAMES]
    return features_df


def compute_healthy_reference_baseline(train_df: pd.DataFrame, healthy_cycle_threshold: int = 30) -> dict:
    """
    Calculates reference baseline metrics (mean, std, 5th, 95th percentiles)
    from initial healthy cycles across training engines.
    Used for sensor deviation scoring and diagnostic anomaly visualization.
    """
    healthy_data = train_df[train_df['cycle'] <= healthy_cycle_threshold]
    baselines = {}
    for col in SENSOR_COLUMNS:
        series = healthy_data[col]
        baselines[col] = {
            'mean': float(series.mean()),
            'std': float(series.std()),
            'min': float(series.min()),
            'max': float(series.max()),
            'p05': float(series.quantile(0.05)),
            'p95': float(series.quantile(0.95)),
            'meta': SENSOR_METADATA.get(col, {})
        }
    return baselines
