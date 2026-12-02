"""
AeroGuard - SHAP Explainable AI (XAI) Module
Provides global and local SHapley Additive exPlanations (SHAP) for Random Forest
and XGBoost RUL regression models using the canonical 87 sliding-window features.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import preprocessing as prep

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

STAT_SUFFIX_LABELS = {
    'last': 'Latest',
    'mean': '30-Cycle Mean',
    'std': '30-Cycle Std',
    'roc': 'Rate of Change'
}


def get_feature_display_name(feature_name: str) -> str:
    """Maps canonical feature name (e.g. sensor_3_mean) to an engineering label."""
    if feature_name in prep.SETTING_COLUMNS:
        idx = feature_name.split('_')[1]
        return f"Setting {idx} ({feature_name})"

    parts = feature_name.split('_')
    if len(parts) == 3 and parts[0] == 'sensor':
        sensor_col = f"sensor_{parts[1]}"
        stat_key = parts[2]
        meta = prep.SENSOR_METADATA.get(sensor_col, {})
        short_name = meta.get('name', sensor_col)
        stat_label = STAT_SUFFIX_LABELS.get(stat_key, stat_key)
        return f"{short_name} ({stat_label})"
    return feature_name


def get_tree_explainer(model: Any):
    """Creates a SHAP TreeExplainer for Random Forest or XGBoost."""
    if not SHAP_AVAILABLE:
        raise ImportError(
            "The 'shap' package is not installed. Run 'pip install shap' to enable Explainable AI."
        )
    return shap.TreeExplainer(model)


def _extract_expected_value(explainer: Any) -> float:
    """Normalizes SHAP expected_value across Random Forest and XGBoost versions."""
    ev = np.asarray(explainer.expected_value, dtype=float).ravel()
    return float(ev[0]) if len(ev) > 0 else 0.0


def compute_global_shap(
    model: Any,
    X_data: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
    max_samples: int = 200,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    Computes global SHAP values on a reproducible subsample of the evaluation matrix.
    Returns global mean(|SHAP|) importance table and raw SHAP matrix for beeswarm plots.
    """
    if feature_names is None:
        feature_names = list(X_data.columns)

    X_ordered = X_data[feature_names].copy()
    if len(X_ordered) > max_samples:
        X_eval = X_ordered.sample(n=max_samples, random_state=random_seed)
    else:
        X_eval = X_ordered

    explainer = get_tree_explainer(model)
    shap_vals = np.asarray(explainer.shap_values(X_eval), dtype=float)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 0]

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)

    global_df = pd.DataFrame({
        'feature': feature_names,
        'display_name': [get_feature_display_name(f) for f in feature_names],
        'mean_abs_shap': mean_abs,
        'mean_signed_shap': mean_signed
    }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)

    return {
        'global_importance': global_df,
        'shap_values': shap_vals,
        'X_eval': X_eval.reset_index(drop=True),
        'base_value': _extract_expected_value(explainer),
        'sample_count': int(len(X_eval))
    }


def compute_local_shap(
    model: Any,
    X_single: pd.DataFrame,
    feature_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Computes local SHAP explanation for a single engine observation (1 x 87).
    Shows whether each feature increases or decreases predicted RUL.
    """
    if feature_names is None:
        feature_names = list(X_single.columns)

    X_row = X_single[feature_names].iloc[[0]].copy()
    explainer = get_tree_explainer(model)
    shap_vals = np.asarray(explainer.shap_values(X_row), dtype=float).ravel()
    base_value = _extract_expected_value(explainer)
    model_pred = float(np.clip(model.predict(X_row)[0], 0.0, 125.0))

    row_values = X_row.iloc[0].values.astype(float)
    contributions_df = pd.DataFrame({
        'feature': feature_names,
        'display_name': [get_feature_display_name(f) for f in feature_names],
        'feature_value': row_values,
        'shap_value': shap_vals,
        'abs_shap': np.abs(shap_vals),
        'direction': np.where(
            shap_vals >= 0,
            'Increases RUL (+)',
            'Decreases RUL (-)'
        )
    }).sort_values('abs_shap', ascending=False).reset_index(drop=True)

    return {
        'base_value': float(base_value),
        'raw_shap_sum': float(base_value + np.sum(shap_vals)),
        'predicted_rul': model_pred,
        'contributions': contributions_df
    }


def plot_global_shap_bar(
    global_df: pd.DataFrame,
    model_name: str,
    top_n: int = 15
) -> go.Figure:
    """Interactive Plotly horizontal bar chart of global mean |SHAP| feature importance."""
    top_df = global_df.head(top_n).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top_df['mean_abs_shap'],
        y=top_df['display_name'],
        orientation='h',
        marker=dict(
            color=top_df['mean_abs_shap'],
            colorscale=[[0.0, '#99F6E4'], [1.0, '#0F766E']]
        ),
        text=[f"{v:.2f} cyc" for v in top_df['mean_abs_shap']],
        textposition='outside',
        hovertemplate="<b>%{y}</b><br>Mean |SHAP Impact|: %{x:.3f} cycles<extra></extra>"
    ))
    fig.update_layout(
        template="plotly_white",
        font=dict(color="#0F172A"),
        title=f"Global Feature Importance (Mean |SHAP|) – {model_name}",
        xaxis=dict(title="Mean Absolute SHAP Value (Impact on RUL in Cycles)", gridcolor="#F1F5F9"),
        yaxis=dict(title="", automargin=True),
        height=440,
        margin=dict(t=45, b=30, l=10, r=55),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF"
    )
    return fig


def plot_shap_summary_beeswarm(
    shap_values: np.ndarray,
    X_eval: pd.DataFrame,
    feature_names: List[str],
    model_name: str,
    top_n: int = 12
) -> go.Figure:
    """
    Interactive Plotly SHAP Summary (Beeswarm-style) plot.
    Displays both feature impact direction (x-axis) and normalized feature magnitude (color).
    """
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    top_indices = np.argsort(mean_abs)[::-1][:top_n][::-1]

    rng = np.random.default_rng(42)
    fig = go.Figure()

    for pos, feat_idx in enumerate(top_indices):
        fname = feature_names[feat_idx]
        disp = get_feature_display_name(fname)
        sv = shap_values[:, feat_idx]
        fv = X_eval.iloc[:, feat_idx].values.astype(float)

        f_min, f_max = np.nanmin(fv), np.nanmax(fv)
        if f_max - f_min > 1e-9:
            norm_fv = (fv - f_min) / (f_max - f_min)
        else:
            norm_fv = np.full_like(fv, 0.5)

        jitter = rng.uniform(-0.24, 0.24, size=len(sv))
        fig.add_trace(go.Scatter(
            x=sv,
            y=np.full_like(sv, pos, dtype=float) + jitter,
            mode='markers',
            name=disp,
            showlegend=False,
            marker=dict(
                size=6,
                opacity=0.82,
                color=norm_fv,
                colorscale=[[0.0, '#2563EB'], [0.5, '#94A3B8'], [1.0, '#DC2626']],
                showscale=(pos == top_indices[-1]),
                colorbar=dict(
                    title="Feature<br>Value",
                    tickvals=[0.05, 0.95],
                    ticktext=["Low", "High"],
                    thickness=12,
                    len=0.7
                ) if pos == top_indices[-1] else None
            ),
            customdata=np.column_stack([fv, np.repeat(disp, len(sv))]),
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "SHAP Impact: %{x:+.2f} cycles<br>"
                "Feature Value: %{customdata[0]:.3f}<extra></extra>"
            )
        ))

    y_labels = [get_feature_display_name(feature_names[i]) for i in top_indices]
    fig.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#475569")
    fig.update_layout(
        template="plotly_white",
        font=dict(color="#0F172A"),
        title=f"SHAP Summary Plot (Feature Impact & Value Direction) – {model_name}",
        xaxis=dict(title="SHAP Value (Impact on Predicted RUL in Cycles)", gridcolor="#F1F5F9"),
        yaxis=dict(
            tickmode='array',
            tickvals=list(range(len(top_indices))),
            ticktext=y_labels,
            automargin=True,
            gridcolor="#F8FAFC"
        ),
        height=440,
        margin=dict(t=45, b=30, l=10, r=40),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF"
    )
    return fig


def plot_local_shap_waterfall(
    local_res: Dict[str, Any],
    model_name: str,
    top_n: int = 10
) -> go.Figure:
    """
    Interactive Plotly local waterfall-style explanation for an individual engine prediction.
    Shows base expected value, top positive/negative feature contributions, and final RUL.
    """
    contrib = local_res['contributions']
    top_df = contrib.head(top_n).copy()
    remaining_sum = float(contrib.iloc[top_n:]['shap_value'].sum()) if len(contrib) > top_n else 0.0

    # Order from smallest to largest absolute impact or top-down
    labels = ["Base Expected RUL"]
    measures = ["absolute"]
    values = [local_res['base_value']]
    texts = [f"{local_res['base_value']:.1f}"]

    if abs(remaining_sum) > 1e-4:
        labels.append(f"Other {len(contrib) - top_n} Features")
        measures.append("relative")
        values.append(remaining_sum)
        texts.append(f"{remaining_sum:+.2f}")

    # Plot top features from 10th to 1st so #1 appears right before final total
    for _, row in top_df.iloc[::-1].iterrows():
        labels.append(f"{row['display_name']} = {row['feature_value']:.2f}")
        measures.append("relative")
        values.append(float(row['shap_value']))
        texts.append(f"{row['shap_value']:+.2f}")

    labels.append("Final Predicted RUL")
    measures.append("total")
    values.append(local_res['raw_shap_sum'])
    texts.append(f"{local_res['predicted_rul']:.1f} cyc")

    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=measures,
        y=labels,
        x=values,
        text=texts,
        textposition="outside",
        connector={"line": {"color": "#94A3B8", "width": 1, "dash": "dot"}},
        increasing={"marker": {"color": "#0F766E"}},
        decreasing={"marker": {"color": "#DC2626"}},
        totals={"marker": {"color": "#1E293B"}}
    ))

    fig.update_layout(
        template="plotly_white",
        font=dict(color="#0F172A"),
        title=f"Local SHAP Waterfall Explanation – {model_name}",
        xaxis=dict(title="Remaining Useful Life (Cycles)", gridcolor="#F1F5F9"),
        yaxis=dict(automargin=True),
        height=460,
        margin=dict(t=45, b=30, l=10, r=65),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF"
    )
    return fig


def save_global_shap_artifacts(
    models_dir: str = 'models',
    data_dir: str = 'data',
    max_samples: int = 200,
    random_seed: int = 42
) -> Dict[str, Any]:
    """
    Computes and saves global SHAP importance summaries for both Random Forest and XGBoost
    on the held-out validation engines (no test-set leakage).
    """
    import joblib

    models_path = Path(models_dir)
    rf_model = joblib.load(models_path / 'random_forest.pkl')
    xgb_model = joblib.load(models_path / 'xgboost.pkl')

    with open(models_path / 'feature_config.json', 'r') as f:
        cfg = json.load(f)

    val_engines = cfg['val_engines']
    feature_names = cfg['feature_names']
    window_size = cfg.get('window_size', 30)

    train_df, _, _ = prep.load_raw_data(data_dir=data_dir, subset='FD001')
    val_df = train_df[train_df['engine_id'].isin(val_engines)].copy()
    X_val = prep.extract_window_features(val_df, window_size=window_size)[feature_names]

    xgb_res = compute_global_shap(xgb_model, X_val, feature_names, max_samples=max_samples, random_seed=random_seed)
    rf_res = compute_global_shap(rf_model, X_val, feature_names, max_samples=max_samples, random_seed=random_seed)

    payload = {
        'sample_count': xgb_res['sample_count'],
        'validation_engines': [int(e) for e in val_engines],
        'xgboost': {
            'base_value': xgb_res['base_value'],
            'top_features': xgb_res['global_importance'].head(20).to_dict(orient='records')
        },
        'random_forest': {
            'base_value': rf_res['base_value'],
            'top_features': rf_res['global_importance'].head(20).to_dict(orient='records')
        }
    }

    out_path = models_path / 'shap_global_summary.json'
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)

    return payload
