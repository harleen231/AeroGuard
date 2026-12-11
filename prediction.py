"""
AeroGuard - Prediction Engine & Health Diagnostics System
Handles model loading, input validation, 87-feature generation,
RUL prediction, health classification, and sensor deviation analysis.
"""

import os
import json
from pathlib import Path
from typing import Dict, Tuple, Any, Optional, List
import numpy as np
import pandas as pd
import joblib

import preprocessing as prep
import uncertainty as unc

MODELS_DIR = Path('models')
DATA_DIR = Path('data')

# Health status definitions
STATUS_HEALTHY = 'Healthy'
STATUS_ATTENTION = 'Attention'
STATUS_WARNING = 'Warning'
STATUS_CRITICAL = 'Critical'

STATUS_CONFIG = {
    STATUS_HEALTHY: {
        'label': 'Healthy',
        'badge_class': 'status-healthy',
        'color': '#078F83',
        'bg_color': '#E4F5EF',
        'action': 'Continue routine operational monitoring.',
        'priority': 4,
        'urgency': 'Low'
    },
    STATUS_ATTENTION: {
        'label': 'Attention',
        'badge_class': 'status-attention',
        'color': '#D97706',
        'bg_color': '#FEF3C7',
        'action': 'Schedule preventive inspection during upcoming turnaround.',
        'priority': 3,
        'urgency': 'Medium'
    },
    STATUS_WARNING: {
        'label': 'Warning',
        'badge_class': 'status-warning',
        'color': '#EA580C',
        'bg_color': '#FFEDD5',
        'action': 'Prioritize borescopic inspection and component health check.',
        'priority': 2,
        'urgency': 'High'
    },
    STATUS_CRITICAL: {
        'label': 'Critical',
        'badge_class': 'status-critical',
        'color': '#DC2626',
        'bg_color': '#FEE2E2',
        'action': 'Immediate maintenance assessment and grounding evaluation.',
        'priority': 1,
        'urgency': 'Immediate'
    }
}

# Empirical Operational Presets for Interactive Parameter Simulation
PARAMETER_PRESETS = {
    'Healthy': {
        'cycle': 30, 'setting_1': -0.0022, 'setting_2': 0.0000, 'setting_3': 100.0,
        'sensor_1': 518.67, 'sensor_2': 642.20, 'sensor_3': 1593.52, 'sensor_4': 1396.08,
        'sensor_5': 14.62, 'sensor_6': 21.61, 'sensor_7': 554.37, 'sensor_8': 2388.07,
        'sensor_9': 9045.62, 'sensor_10': 1.30, 'sensor_11': 47.40, 'sensor_12': 522.19,
        'sensor_13': 2388.00, 'sensor_14': 8137.86, 'sensor_15': 8.4065, 'sensor_16': 0.03,
        'sensor_17': 390.0, 'sensor_18': 2388.0, 'sensor_19': 100.0, 'sensor_20': 39.05,
        'sensor_21': 23.4110
    },
    'Attention': {
        'cycle': 150, 'setting_1': 0.0010, 'setting_2': -0.0003, 'setting_3': 100.0,
        'sensor_1': 518.67, 'sensor_2': 643.06, 'sensor_3': 1589.01, 'sensor_4': 1409.22,
        'sensor_5': 14.62, 'sensor_6': 21.61, 'sensor_7': 553.57, 'sensor_8': 2388.12,
        'sensor_9': 9044.76, 'sensor_10': 1.30, 'sensor_11': 47.60, 'sensor_12': 520.50,
        'sensor_13': 2388.21, 'sensor_14': 8122.99, 'sensor_15': 8.4726, 'sensor_16': 0.03,
        'sensor_17': 394.0, 'sensor_18': 2388.0, 'sensor_19': 100.0, 'sensor_20': 38.68,
        'sensor_21': 23.2082
    },
    'Warning': {
        'cycle': 165, 'setting_1': 0.0010, 'setting_2': 0.0004, 'setting_3': 100.0,
        'sensor_1': 518.67, 'sensor_2': 642.76, 'sensor_3': 1597.03, 'sensor_4': 1408.09,
        'sensor_5': 14.62, 'sensor_6': 21.61, 'sensor_7': 552.79, 'sensor_8': 2388.19,
        'sensor_9': 9039.09, 'sensor_10': 1.30, 'sensor_11': 47.89, 'sensor_12': 520.69,
        'sensor_13': 2388.24, 'sensor_14': 8126.53, 'sensor_15': 8.4922, 'sensor_16': 0.03,
        'sensor_17': 393.0, 'sensor_18': 2388.0, 'sensor_19': 100.0, 'sensor_20': 38.59,
        'sensor_21': 23.2129
    },
    'Critical': {
        'cycle': 192, 'setting_1': 0.0009, 'setting_2': 0.0000, 'setting_3': 100.0,
        'sensor_1': 518.67, 'sensor_2': 643.54, 'sensor_3': 1601.41, 'sensor_4': 1427.20,
        'sensor_5': 14.62, 'sensor_6': 21.61, 'sensor_7': 551.25, 'sensor_8': 2388.32,
        'sensor_9': 9033.22, 'sensor_10': 1.30, 'sensor_11': 48.25, 'sensor_12': 520.08,
        'sensor_13': 2388.32, 'sensor_14': 8110.93, 'sensor_15': 8.5113, 'sensor_16': 0.03,
        'sensor_17': 396.0, 'sensor_18': 2388.0, 'sensor_19': 100.0, 'sensor_20': 38.48,
        'sensor_21': 22.9649
    }
}


class AeroGuardPredictor:
    """Singleton-style or cached predictor instance for AeroGuard."""

    def __init__(self, models_dir: str = 'models'):
        self.models_dir = Path(models_dir)
        self.rf_model = None
        self.xgb_model = None
        self.rf_tuned_model = None
        self.xgb_tuned_model = None
        self.metrics = None
        self.feature_config = None
        self.uncertainty_calibration = None
        self.healthy_baselines = {}
        self.load_artifacts()

    def load_artifacts(self):
        """Loads models, feature configurations, uncertainty calibration, and baseline statistics."""
        rf_path = self.models_dir / 'random_forest.pkl'
        xgb_path = self.models_dir / 'xgboost.pkl'
        rf_tuned_path = self.models_dir / 'random_forest_tuned.pkl'
        xgb_tuned_path = self.models_dir / 'xgboost_tuned.pkl'
        metrics_path = self.models_dir / 'model_metrics.json'
        config_path = self.models_dir / 'feature_config.json'

        if not rf_path.exists() or not xgb_path.exists():
            import train
            train.run_training_pipeline(data_dir=str(DATA_DIR), models_dir=str(self.models_dir))

        try:
            self.rf_model = joblib.load(rf_path)
            self.xgb_model = joblib.load(xgb_path)
        except Exception:
            # Handle scikit-learn / Cython pickle incompatibility (e.g., cinit() arg mismatch across Python envs)
            import train
            train.run_training_pipeline(data_dir=str(DATA_DIR), models_dir=str(self.models_dir))
            self.rf_model = joblib.load(rf_path)
            self.xgb_model = joblib.load(xgb_path)

        try:
            if rf_tuned_path.exists():
                self.rf_tuned_model = joblib.load(rf_tuned_path)
            if xgb_tuned_path.exists():
                self.xgb_tuned_model = joblib.load(xgb_tuned_path)
        except Exception:
            self.rf_tuned_model = None
            self.xgb_tuned_model = None

        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                self.metrics = json.load(f)

        if config_path.exists():
            with open(config_path, 'r') as f:
                self.feature_config = json.load(f)
                self.healthy_baselines = self.feature_config.get('healthy_baselines', {})

        self.uncertainty_calibration = unc.load_uncertainty_calibration(str(self.models_dir))

    def has_tuned_models(self) -> bool:
        """Returns True if tuned model artifacts are loaded."""
        return self.rf_tuned_model is not None and self.xgb_tuned_model is not None

    def get_model(self, model_name: str, use_tuned: bool = False):
        """Returns the requested model instance (baseline or tuned)."""
        name_clean = model_name.lower().replace(' ', '').replace('_', '')
        if 'xgb' in name_clean:
            if use_tuned and self.xgb_tuned_model is not None:
                return self.xgb_tuned_model, 'XGBoost (Tuned)'
            return self.xgb_model, 'XGBoost'
        if use_tuned and self.rf_tuned_model is not None:
            return self.rf_tuned_model, 'Random Forest (Tuned)'
        return self.rf_model, 'Random Forest'

    @staticmethod
    def classify_health(predicted_rul: float) -> Dict[str, Any]:
        """
        Classifies engine health according to project specifications:
        - Above 75 cycles: Healthy
        - 31–75 cycles: Attention
        - 11–30 cycles: Warning
        - 10 or below: Critical
        """
        rul_val = float(predicted_rul)
        if rul_val > 75.0:
            status = STATUS_HEALTHY
        elif rul_val >= 31.0:
            status = STATUS_ATTENTION
        elif rul_val >= 11.0:
            status = STATUS_WARNING
        else:
            status = STATUS_CRITICAL

        info = dict(STATUS_CONFIG[status])
        info['status'] = status
        info['rul'] = round(rul_val, 1)
        return info

    def validate_input_sequence(self, df: pd.DataFrame, min_cycles: int = 30) -> Tuple[bool, str, pd.DataFrame]:
        """
        Strictly validates the 30-cycle operational input:
        - Must contain at least 30 rows.
        - Must have necessary settings and sensor columns.
        - Validates numeric types and checks for empty/NaN cells.
        """
        if df is None or len(df) == 0:
            return False, "Input data is completely empty.", df

        if len(df) < min_cycles:
            return (
                False,
                f"Input sequence contains {len(df)} operational cycles. "
                f"A complete {min_cycles}-cycle operational history is required for feature extraction.",
                df
            )

        df_clean = df.copy()

        # Handle column naming flexibility (e.g. s1 -> sensor_1, setting1 -> setting_1)
        rename_map = {}
        for c in df_clean.columns:
            c_str = str(c).strip().lower()
            if c_str in ['cycle', 'cycles', 'time']:
                rename_map[c] = 'cycle'
            elif c_str.startswith('setting_'):
                pass
            elif c_str.startswith('setting'):
                suffix = c_str.replace('setting', '').strip(' _-')
                if suffix in ['1', '2', '3']:
                    rename_map[c] = f"setting_{suffix}"
            elif c_str.startswith('sensor_'):
                pass
            elif c_str.startswith('sensor'):
                suffix = c_str.replace('sensor', '').strip(' _-')
                if suffix.isdigit():
                    rename_map[c] = f"sensor_{suffix}"
            elif c_str.startswith('s') and len(c_str) <= 4:
                suffix = c_str[1:].strip(' _-')
                if suffix.isdigit():
                    rename_map[c] = f"sensor_{suffix}"
        if rename_map:
            df_clean = df_clean.rename(columns=rename_map)

        # Check required columns
        req_settings = prep.SETTING_COLUMNS
        req_sensors = prep.SENSOR_COLUMNS

        missing_settings = [s for s in req_settings if s not in df_clean.columns]
        missing_sensors = [s for s in req_sensors if s not in df_clean.columns]

        if missing_settings or missing_sensors:
            missing = missing_settings + missing_sensors
            return (
                False,
                f"Missing required columns: {missing[:5]}{'...' if len(missing) > 5 else ''}. "
                f"Expected setting_1..3 and sensor_1..21.",
                df_clean
            )

        # Coerce to numeric
        try:
            for col in req_settings + req_sensors:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        except Exception as e:
            return False, f"Failed converting input columns to numeric values: {e}", df_clean

        if df_clean[req_settings + req_sensors].isna().any().any():
            return False, "Input data contains NaN or unparseable numeric values.", df_clean

        # Sort by cycle if available
        if 'cycle' in df_clean.columns:
            cycle_s = pd.to_numeric(df_clean['cycle'], errors='coerce')
            if cycle_s.isna().any():
                cycle_s = cycle_s.fillna(pd.Series(range(1, len(df_clean)+1), index=df_clean.index))
            df_clean['cycle'] = cycle_s
            df_clean = df_clean.sort_values('cycle')

        return True, "Validation successful.", df_clean

    def predict_single(
        self,
        df_30_cycles: pd.DataFrame,
        model_name: str = 'XGBoost',
        confidence_level: float = 0.90,
        use_tuned: bool = False
    ) -> Dict[str, Any]:
        """
        Performs end-to-end inference for a single 30-cycle operational sequence:
        1. Validates input
        2. Computes 87 canonical sliding-window features
        3. Predicts Remaining Useful Life (RUL) clipped to [0, 125]
        4. Computes conformal uncertainty interval (90% or 95%)
        5. Classifies health status
        6. Performs sensor deviation analysis against healthy baseline
        """
        valid, msg, clean_df = self.validate_input_sequence(df_30_cycles, min_cycles=30)
        if not valid:
            raise ValueError(msg)

        # Extract features for the 30-cycle sequence
        features = prep.extract_single_engine_window(clean_df, window_size=30)

        # Load selected model
        model, canonical_name = self.get_model(model_name, use_tuned=use_tuned)
        pred_rul = float(np.clip(model.predict(features)[0], 0.0, 125.0))

        # Conformal prediction uncertainty interval
        uncertainty_info = unc.compute_prediction_interval(
            predicted_rul=pred_rul,
            model_name=canonical_name,
            confidence_level=confidence_level,
            calibration_data=self.uncertainty_calibration,
            rul_cap=125.0
        )

        # Health classification
        health_info = self.classify_health(pred_rul)

        # Current cycle
        current_cycle = int(clean_df['cycle'].iloc[-1]) if 'cycle' in clean_df.columns else len(clean_df)

        # Sensor deviation analysis
        deviations = self.analyze_sensor_deviations(clean_df.tail(30))

        return {
            'predicted_rul': round(pred_rul, 1),
            'model_used': canonical_name,
            'health_info': health_info,
            'uncertainty': uncertainty_info,
            'current_cycle': current_cycle,
            'deviations': deviations,
            'features': features
        }

    def build_window_from_parameters(
        self,
        param_dict: Dict[str, float],
        base_sequence: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Constructs a complete, valid 30-cycle operational sequence from user-entered parameter values.
        Ensures physical realism, chronological validity, and dynamic rolling window integration.
        """
        if base_sequence is not None and len(base_sequence) >= 30:
            df_window = base_sequence.tail(30).copy().reset_index(drop=True)
        else:
            # Use cached reference templates across life stages to preserve realistic physical variance & noise
            if not hasattr(self, '_template_healthy') or self._template_healthy is None:
                try:
                    train_df, _, _ = prep.load_raw_data(data_dir=str(DATA_DIR))
                    e1 = train_df[train_df['engine_id'] == 1]
                    self._template_healthy = e1[e1['cycle'] <= 30].tail(30).copy().reset_index(drop=True)
                    self._template_attention = e1[e1['cycle'] <= 150].tail(30).copy().reset_index(drop=True)
                    self._template_warning = e1[e1['cycle'] <= 165].tail(30).copy().reset_index(drop=True)
                    self._template_critical = e1[e1['cycle'] <= 192].tail(30).copy().reset_index(drop=True)
                except Exception:
                    self._template_healthy = None

            c_val = int(param_dict.get('cycle', 30))
            t30 = float(param_dict.get('sensor_3', 1587.0))

            if self._template_healthy is not None:
                if c_val <= 80 or t30 <= 1588.0:
                    df_window = self._template_healthy.copy()
                elif c_val <= 155 or t30 <= 1594.0:
                    df_window = self._template_attention.copy()
                elif c_val <= 175 or t30 <= 1598.0:
                    df_window = self._template_warning.copy()
                else:
                    df_window = self._template_critical.copy()
            else:
                rows = []
                for c in range(1, 31):
                    r = {'cycle': c}
                    for s in prep.SETTING_COLUMNS:
                        r[s] = float(param_dict.get(s, 0.0))
                    for s in prep.SENSOR_COLUMNS:
                        r[s] = float(self.healthy_baselines.get(s, {}).get('mean', 0.0))
                    rows.append(r)
                df_window = pd.DataFrame(rows)

        # Shift settings to user-defined values
        for s in prep.SETTING_COLUMNS:
            if s in param_dict:
                df_window[s] = float(param_dict[s])

        # Shift sensors across window so latest cycle equals user input while preserving noise profile
        for s in prep.SENSOR_COLUMNS:
            if s in param_dict:
                target_val = float(param_dict[s])
                curr_last = float(df_window[s].iloc[-1])
                delta = target_val - curr_last
                df_window[s] = df_window[s] + delta
                df_window.loc[len(df_window) - 1, s] = target_val

        # Assign cycle numbers
        current_cycle = int(param_dict.get('cycle', 30))
        start_cycle = max(1, current_cycle - 29)
        df_window['cycle'] = np.arange(start_cycle, start_cycle + len(df_window))

        return df_window

    def predict_from_parameters(
        self,
        param_dict: Dict[str, float],
        base_sequence: Optional[pd.DataFrame] = None,
        model_name: str = 'XGBoost',
        confidence_level: float = 0.90,
        use_tuned: bool = False
    ) -> Dict[str, Any]:
        """
        Generates RUL prediction, uncertainty interval, health diagnosis, and deviation analysis
        directly from user-entered parameter values (settings and 21 sensors).
        """
        window_df = self.build_window_from_parameters(param_dict, base_sequence=base_sequence)
        res = self.predict_single(
            window_df,
            model_name=model_name,
            confidence_level=confidence_level,
            use_tuned=use_tuned
        )
        res['input_window'] = window_df
        res['user_parameters'] = param_dict
        return res

    def compare_models(self, df_30_cycles: pd.DataFrame, use_tuned: bool = False) -> Dict[str, Any]:
        """
        Runs both Random Forest and XGBoost on the identical 30-cycle feature vector
        to provide a direct, transparent model comparison.
        """
        valid, msg, clean_df = self.validate_input_sequence(df_30_cycles, min_cycles=30)
        if not valid:
            raise ValueError(msg)

        features = prep.extract_single_engine_window(clean_df, window_size=30)

        rf_m, _ = self.get_model('Random Forest', use_tuned=use_tuned)
        xgb_m, _ = self.get_model('XGBoost', use_tuned=use_tuned)
        rf_pred = float(np.clip(rf_m.predict(features)[0], 0.0, 125.0))
        xgb_pred = float(np.clip(xgb_m.predict(features)[0], 0.0, 125.0))

        diff = xgb_pred - rf_pred
        abs_diff = abs(diff)

        rf_health = self.classify_health(rf_pred)
        xgb_health = self.classify_health(xgb_pred)

        return {
            'random_forest': {
                'predicted_rul': round(rf_pred, 1),
                'health': rf_health
            },
            'xgboost': {
                'predicted_rul': round(xgb_pred, 1),
                'health': xgb_health
            },
            'difference': round(diff, 1),
            'abs_difference': round(abs_diff, 1),
            'consensus': rf_health['status'] == xgb_health['status']
        }

    def analyze_sensor_deviations(self, df_30_cycles: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Analyzes the latest sensor readings against observed healthy training baselines.
        Computes Z-scores, deviation magnitude, and flags abnormal shifts.
        """
        deviations = []
        latest_row = df_30_cycles.iloc[-1]

        for s_col in prep.SENSOR_COLUMNS:
            base = self.healthy_baselines.get(s_col, {})
            if not base:
                continue

            meta = base.get('meta', {})
            if meta.get('constant', False):
                continue  # Skip constant sensors from deviation alerts

            val = float(latest_row[s_col])
            mean = float(base.get('mean', 0.0))
            std = float(base.get('std', 1.0))
            p05 = float(base.get('p05', val))
            p95 = float(base.get('p95', val))

            z_score = (val - mean) / std if std > 1e-6 else 0.0
            is_outside_range = val < p05 or val > p95
            is_severe = abs(z_score) >= 2.5

            if abs(z_score) >= 1.5 or is_outside_range:
                direction = 'Elevated' if z_score > 0 else 'Depressed'
                deviations.append({
                    'sensor': s_col,
                    'name': meta.get('name', s_col),
                    'desc': meta.get('desc', s_col),
                    'unit': meta.get('unit', ''),
                    'current_value': round(val, 3),
                    'healthy_mean': round(mean, 3),
                    'healthy_range': [round(p05, 3), round(p95, 3)],
                    'z_score': round(z_score, 2),
                    'direction': direction,
                    'is_severe': is_severe,
                    'severity': 'High' if is_severe else 'Moderate'
                })

        # Sort by absolute Z-score descending
        deviations.sort(key=lambda d: abs(d['z_score']), reverse=True)
        return deviations

    def get_fleet_predictions(self, df: pd.DataFrame, model_name: str = 'XGBoost') -> pd.DataFrame:
        """
        Computes current health status, predicted RUL, priority, and maintenance actions
        for all engines in the provided dataset.
        """
        last_indices = df.groupby('engine_id')['cycle'].idxmax()
        df_last = df.loc[last_indices].copy()

        # Compute sliding window features
        features_all = prep.extract_window_features(df, window_size=30)
        fleet_features = features_all.loc[last_indices]

        model, model_str = self.get_model(model_name)
        preds = model.predict(fleet_features)

        records = []
        for idx, (row_idx, row) in enumerate(df_last.iterrows()):
            e_id = int(row['engine_id'])
            cycle = int(row['cycle'])
            pred_rul = max(0.0, float(preds[idx]))
            health_info = self.classify_health(pred_rul)

            # Analyze recent 30-cycle sensor behaviour
            e_30 = df[df['engine_id'] == e_id].tail(30)
            devs = self.analyze_sensor_deviations(e_30)
            top_dev_str = ", ".join([d['name'] for d in devs[:3]]) if devs else "Nominal"

            # Formulate transparent engineering reasoning
            if health_info['status'] == STATUS_CRITICAL:
                reason = f"RUL critically low (≤10 cycles). Acute drift in {top_dev_str}."
            elif health_info['status'] == STATUS_WARNING:
                reason = f"RUL within warning threshold (11-30 cycles). {len(devs)} sensors deviating ({top_dev_str})."
            elif health_info['status'] == STATUS_ATTENTION:
                reason = f"Early degradation stage (31-75 cycles). {top_dev_str} showing minor drift."
            else:
                reason = "Nominal operating profile. Sensor parameters within reference baseline tolerances."

            records.append({
                'engine_id': e_id,
                'latest_cycle': cycle,
                'predicted_rul': round(pred_rul, 1),
                'status': health_info['status'],
                'priority_rank': health_info['priority'],
                'urgency': health_info['urgency'],
                'color': health_info['color'],
                'bg_color': health_info['bg_color'],
                'suggested_action': health_info['action'],
                'reason': reason,
                'deviation_count': len(devs),
                'top_deviations': top_dev_str,
                'model_used': model_str
            })

        fleet_df = pd.DataFrame(records).sort_values(['priority_rank', 'predicted_rul'], ascending=[True, True])
        return fleet_df


# Global cached helper
_PREDICTOR_INSTANCE = None

def get_predictor() -> AeroGuardPredictor:
    """Returns singleton instance of AeroGuardPredictor."""
    global _PREDICTOR_INSTANCE
    if _PREDICTOR_INSTANCE is None:
        _PREDICTOR_INSTANCE = AeroGuardPredictor()
    return _PREDICTOR_INSTANCE
