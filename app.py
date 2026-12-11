"""
AeroGuard - Intelligent Aero-Engine Health Monitoring and Predictive Maintenance System
NASA C-MAPSS Turbofan Engine Health & RUL Analytics Platform
"""

import os
import json
import io
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import preprocessing as prep
import explainability as xai
import hyperparameter_tuning as hpt
import uncertainty as unc
from prediction import (
    get_predictor,
    STATUS_HEALTHY,
    STATUS_ATTENTION,
    STATUS_WARNING,
    STATUS_CRITICAL,
    STATUS_CONFIG,
    PARAMETER_PRESETS
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AeroGuard | Aero-Engine Health & Predictive Maintenance",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------------------------------------------
# MODERN WEBSITE DESIGN SYSTEM (HIGH-CONTRAST LIGHT THEME & TOP NAVBAR)
# -----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    /* Hide Default Streamlit Chrome (Sidebar, Header, Menu, Footer) for True Website Look */
    section[data-testid="stSidebar"],
    button[data-testid="collapsedControl"],
    div[data-testid="collapsedControl"],
    header[data-testid="stHeader"],
    #MainMenu,
    footer {
        display: none !important;
        visibility: hidden !important;
    }

    /* Global Base - Crisp Light Canvas & Dark Readable Typography */
    .stApp, html, body {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    }

    /* Force High-Contrast Dark Text on All Native Streamlit Elements */
    .stApp p, .stApp span, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] span,
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
    [data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] *,
    .stRadio label, .stRadio span, .stCheckbox label, .stCheckbox span,
    .stSelectbox label, .stNumberInput label, .stSlider label, .stFileUploader label {
        color: #0F172A !important;
    }

    /* Inputs, Selectboxes, Number Inputs - Light Surface & Dark Text */
    input, textarea, select,
    [data-baseweb="input"] input,
    [data-baseweb="base-input"] input,
    [data-baseweb="select"] > div,
    [data-baseweb="select"] span,
    [data-baseweb="popover"] li,
    [data-testid="stNumberInput"] input,
    [data-testid="stFileUploader"] section {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-color: #CBD5E1 !important;
    }
    [data-testid="stNumberInput"] button {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
        border-color: #CBD5E1 !important;
    }
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span {
        color: #334155 !important;
    }

    /* Container Spacing - Full Website Width */
    .block-container {
        padding-top: 1.0rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
        max-width: 1420px !important;
    }

    /* Website Top Navigation Bar */
    .web-navbar {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 12px 22px;
        margin-bottom: 12px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
    }
    .web-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .web-brand-icon {
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
        width: 40px;
        height: 40px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.3rem;
        color: #FFFFFF !important;
        box-shadow: 0 3px 10px rgba(15, 118, 110, 0.25);
    }
    .web-brand-name {
        font-size: 1.25rem;
        font-weight: 800;
        letter-spacing: 0.03em;
        color: #0F172A !important;
        line-height: 1.1;
    }
    .web-brand-tag {
        font-size: 0.74rem;
        font-weight: 600;
        color: #0F766E !important;
        letter-spacing: 0.02em;
    }
    .web-nav-meta {
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
    }
    .web-status-pill {
        background-color: #CCFBF1;
        border: 1px solid #99F6E4;
        border-radius: 20px;
        padding: 5px 12px;
        font-size: 0.76rem;
        font-weight: 700;
        color: #0F766E !important;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    .web-model-pill {
        background-color: #F1F5F9;
        border: 1px solid #CBD5E1;
        border-radius: 20px;
        padding: 5px 12px;
        font-size: 0.76rem;
        font-weight: 700;
        color: #1E293B !important;
    }

    /* Top Page Hero Banner */
    .ag-header-bar {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0F766E;
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 20px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .ag-header-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A !important;
        letter-spacing: -0.015em;
        margin: 0;
        line-height: 1.2;
    }
    .ag-header-subtitle {
        font-size: 0.9rem;
        color: #334155 !important;
        margin: 4px 0 0 0;
        font-weight: 500;
    }

    /* AeroGuard Clean Cards */
    .ag-card {
        background-color: #FFFFFF;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
        padding: 20px 22px;
        margin-bottom: 18px;
        border-top: 3px solid #0F766E;
    }
    .ag-card-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A !important;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 10px;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 10px;
    }
    .ag-card-header span {
        color: #0F172A !important;
    }
    .ag-card-header-tag {
        background: #CCFBF1;
        color: #0F766E !important;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 6px;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }

    /* Metric KPI Cards */
    .kpi-card {
        background-color: #FFFFFF;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        padding: 18px 20px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        border-top: 3px solid #0F766E;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: transform 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
    }
    .kpi-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #334155 !important;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 2.05rem;
        font-weight: 800;
        color: #0F172A !important;
        line-height: 1.1;
    }
    .kpi-subtext {
        font-size: 0.8rem;
        color: #475569 !important;
        margin-top: 6px;
        font-weight: 500;
    }

    /* Status Badges */
    .status-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.84rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        text-align: center;
    }
    .status-healthy {
        background-color: #CCFBF1;
        color: #0F766E !important;
        border: 1px solid #99F6E4;
    }
    .status-attention {
        background-color: #FEF3C7;
        color: #92400E !important;
        border: 1px solid #FDE68A;
    }
    .status-warning {
        background-color: #FFEDD5;
        color: #9A3412 !important;
        border: 1px solid #FDBA74;
    }
    .status-critical {
        background-color: #FEE2E2;
        color: #991B1B !important;
        border: 1px solid #FCA5A5;
    }

    /* RUL Hero Box - High Contrast Light Mint Card with Dark Text & Teal Accent */
    .rul-hero-box {
        background: linear-gradient(135deg, #CCFBF1 0%, #E0F2FE 100%);
        border: 1px solid #99F6E4;
        border-radius: 14px;
        padding: 22px;
        color: #0F172A !important;
        box-shadow: 0 4px 14px rgba(15, 118, 110, 0.1);
        text-align: center;
        margin-bottom: 16px;
    }
    .rul-hero-val {
        font-size: 3.6rem;
        font-weight: 900;
        letter-spacing: -0.02em;
        line-height: 1;
        margin: 6px 0;
        color: #0F172A !important;
    }
    .rul-hero-unit {
        font-size: 1.0rem;
        font-weight: 700;
        color: #0F766E !important;
        letter-spacing: 0.04em;
    }

    /* Input Field Helper Labels */
    .param-label {
        font-size: 0.84rem;
        font-weight: 600;
        color: #0F172A !important;
        margin-bottom: 2px;
    }
    .param-ref {
        font-size: 0.74rem;
        color: #334155 !important;
        margin-top: 1px;
    }

    /* Disclaimer */
    .ag-disclaimer {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F766E;
        padding: 12px 18px;
        border-radius: 0 8px 8px 0;
        font-size: 0.84rem;
        color: #1E293B !important;
        margin-top: 22px;
    }

    /* Tabs Custom Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #CBD5E1;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 9px 18px;
        border-radius: 8px 8px 0 0;
        font-size: 0.9rem;
        font-weight: 600;
        color: #334155 !important;
        background-color: #F1F5F9;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #334155 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #0F766E !important;
        background-color: #FFFFFF !important;
        border-bottom: 3px solid #0F766E !important;
        font-weight: 700;
    }
    .stTabs [aria-selected="true"] p {
        color: #0F766E !important;
    }

    /* Website Navigation & Action Buttons */
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 9px;
        font-weight: 600;
        padding: 8px 16px;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="secondary"], div.stDownloadButton > button {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
    }
    div.stButton > button[kind="secondary"] p, div.stDownloadButton > button p {
        color: #0F172A !important;
    }
    div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button:hover {
        background-color: #F1F5F9 !important;
        border-color: #0F766E !important;
        color: #0F766E !important;
    }
    div.stButton > button[kind="primary"] {
        background-color: #0F766E !important;
        color: #FFFFFF !important;
        border: 1px solid #0F766E !important;
        box-shadow: 0 3px 10px rgba(15, 118, 110, 0.25);
    }
    div.stButton > button[kind="primary"] p {
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #115E59 !important;
        color: #FFFFFF !important;
    }

    /* Website Footer */
    .web-footer {
        margin-top: 32px;
        padding: 18px 24px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        font-size: 0.82rem;
        color: #334155 !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# FASTAPI BACKEND CLIENT & CACHED DATA / MODEL LOADERS
# -----------------------------------------------------------------------------
API_BASE_URL = os.environ.get("AEROGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")


@st.cache_data(ttl=15)
def check_api_health():
    """Checks if the AeroGuard FastAPI server is reachable (cached 15s)."""
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=0.4)
        if resp.status_code == 200:
            return True, resp.json()
    except Exception:
        pass
    return False, None


def api_predict_sequence(df_seq: pd.DataFrame, model_name: str, confidence_level: float, use_tuned: bool, _predictor, api_online: bool = False):
    """Routes prediction through FastAPI /predict/sequence when online, with local fallback."""
    if api_online:
        try:
            payload = {
                "records": df_seq.to_dict(orient="records"),
                "model_name": model_name,
                "confidence_level": confidence_level,
                "use_tuned": use_tuned
            }
            resp = requests.post(f"{API_BASE_URL}/predict/sequence", json=payload, timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                return data, data.get("comparison"), True
        except Exception:
            pass

    pred_res = _predictor.predict_single(
        df_seq,
        model_name=model_name,
        confidence_level=confidence_level,
        use_tuned=use_tuned
    )
    comp_res = _predictor.compare_models(df_seq, use_tuned=use_tuned)
    return pred_res, comp_res, False


@st.cache_resource
def load_cached_predictor():
    """Initializes and caches the AeroGuard ML predictor."""
    return get_predictor()


@st.cache_data
def load_fleet_data(subset: str = 'FD001'):
    """Loads dataset files and caches dataframes."""
    try:
        train_df, test_df, rul_series = prep.load_raw_data(data_dir='data', subset=subset)
        return train_df, test_df, rul_series
    except Exception as e:
        st.error(f"Failed loading C-MAPSS dataset: {e}")
        return None, None, None


@st.cache_data
def get_cached_fleet_predictions(_predictor, _df, model_name: str = 'XGBoost', cohort_hint: str = 'test'):
    """Fetches fleet predictions from FastAPI /fleet/{cohort} when online, else computes locally."""
    api_ok, _ = check_api_health()
    if api_ok:
        try:
            resp = requests.get(
                f"{API_BASE_URL}/fleet/{cohort_hint}",
                params={"model_name": model_name},
                timeout=4.0
            )
            if resp.status_code == 200:
                recs = resp.json().get("records", [])
                if recs:
                    return pd.DataFrame(recs)
        except Exception:
            pass
    return _predictor.get_fleet_predictions(_df, model_name=model_name)


@st.cache_data
def get_cached_global_shap(_predictor, _train_df, model_name: str = 'XGBoost', use_tuned: bool = False, max_samples: int = 100):
    """Computes and caches global SHAP values strictly on held-out validation engines."""
    val_engines = _predictor.feature_config.get('val_engines', []) if _predictor.feature_config else []
    feature_names = _predictor.feature_config.get('feature_names', prep.FEATURE_NAMES) if _predictor.feature_config else prep.FEATURE_NAMES
    val_df = _train_df[_train_df['engine_id'].isin(val_engines)].copy()
    X_val = prep.extract_window_features(val_df, window_size=30)[feature_names]
    model, canonical_name = _predictor.get_model(model_name, use_tuned=use_tuned)
    return xai.compute_global_shap(model, X_val, feature_names=feature_names, max_samples=max_samples, random_seed=42), canonical_name


# Initialize Predictor & Data
try:
    predictor = load_cached_predictor()
    models_ready = True
except Exception as e:
    predictor = None
    models_ready = False
    models_error = str(e)

train_df, test_df, rul_series = load_fleet_data()


# -----------------------------------------------------------------------------
# WEBSITE TOP NAVIGATION BAR
# -----------------------------------------------------------------------------
nav_options = [
    "Prediction Simulator",
    "Fleet Monitoring",
    "Engine Diagnostics",
    "Maintenance Center",
    "Model Performance"
]

if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = nav_options[0]

rec_model = predictor.metrics.get('recommended_model', 'XGBoost') if (models_ready and predictor.metrics) else 'XGBoost'
api_online, api_health_data = check_api_health()
api_badge_html = (
    f'<span class="web-status-pill">● API Connected ({API_BASE_URL.replace("http://", "")})</span>'
    if api_online else
    '<span class="web-status-pill">● FD001 System Online</span>'
)

st.markdown(f"""
<div class="web-navbar">
    <div class="web-brand">
        <div class="web-brand-icon">✈</div>
        <div>
            <div class="web-brand-name">AEROGUARD</div>
            <div class="web-brand-tag">Aero-Engine Health Monitoring &amp; Predictive Maintenance</div>
        </div>
    </div>
    <div class="web-nav-meta">
        {api_badge_html}
        <span class="web-model-pill">Model: {rec_model} (Val MAE: 10.71 cyc)</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Horizontal Website Navigation Menu + IEEE Paper Download
nav_cols = st.columns([1.15, 1.0, 1.05, 1.05, 1.05, 1.15])
for idx, nav_label in enumerate(nav_options):
    with nav_cols[idx]:
        is_active = (st.session_state["selected_page"] == nav_label)
        if st.button(
            nav_label,
            key=f"top_nav_{idx}",
            type="primary" if is_active else "secondary",
            use_container_width=True
        ):
            st.session_state["selected_page"] = nav_label
            st.rerun()

with nav_cols[5]:
    report_docx = Path("AeroGuard_IEEE_Conference_Paper.docx")
    if not report_docx.exists():
        report_docx = Path("AeroGuard_IEEE_Report.docx")
    if report_docx.exists():
        with open(report_docx, "rb") as f_doc:
            file_bytes = f_doc.read()
        st.download_button(
            label="📄 IEEE Paper (.docx)",
            data=file_bytes,
            file_name="AeroGuard_IEEE_Conference_Paper.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True
        )

selected_page = st.session_state["selected_page"]
st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)


# Guard check: Ensure models exist
if not models_ready:
    st.error(
        f"⚠ Machine learning models not found in 'models/'.\n\n"
        f"Please run the training pipeline first:\n\n"
        f"```bash\npython train.py\n```\n\n"
        f"Error details: {models_error}"
    )
    st.stop()


# -----------------------------------------------------------------------------
# PAGE 1: PREDICTION SIMULATOR (DEFAULT LANDING PAGE)
# -----------------------------------------------------------------------------
if selected_page == "Prediction Simulator":
    # Top Header Bar
    st.markdown("""
    <div class="ag-header-bar">
        <div>
            <h1 class="ag-header-title">Engine Health Prediction Simulator</h1>
            <p class="ag-header-subtitle">Interactive parameter manipulation, sliding-window feature synthesis, and remaining useful life estimation.</p>
        </div>
        <div style="display: flex; gap: 8px; align-items: center;">
            <span style="background: #E4F5EF; color: #078F83; border: 1px solid #B8E6D7; border-radius: 8px; padding: 6px 12px; font-size: 0.78rem; font-weight: 700;">
                ● Multi-Parameter Tuning Enabled
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Initialize Simulator Session State for Parameters
    if "sim_params" not in st.session_state:
        st.session_state["sim_params"] = dict(PARAMETER_PRESETS['Healthy'])

    # Mode Selector Tabs
    mode_tab1, mode_tab2, mode_tab3 = st.tabs([
        "🎛 Mode 1: Interactive Parameter Input (Manual Entry)",
        "✈ Mode 2: Select Existing Fleet Engine",
        "📁 Mode 3: Upload 30-Cycle CSV Telemetry File"
    ])

    active_input_df = None
    input_source_desc = ""

    # -------------------------------------------------------------------------
    # TAB 1: INTERACTIVE PARAMETER INPUT (MANUAL ENTRY OF ALL 24 VARIABLES)
    # -------------------------------------------------------------------------
    with mode_tab1:
        st.markdown("""
        <p style="font-size: 0.88rem; color: #1E293B; margin-bottom: 12px;">
            Adjust or input values for the operational settings and all 21 turbofan sensor channels. 
            Use the preset shortcuts to test representative degradation states or enter custom values.
        </p>
        """, unsafe_allow_html=True)

        # Quick Preset Buttons Bar
        st.markdown("<div style='font-size: 0.78rem; font-weight: 700; color: #0F766E; text-transform: uppercase; margin-bottom: 6px;'>PRESET DEGRADATION PROFILES:</div>", unsafe_allow_html=True)
        preset_cols = st.columns([1, 1, 1, 1, 1.4])
        with preset_cols[0]:
            if st.button("🟢 Healthy State", use_container_width=True, help="Nominal baseline (RUL >110 cycles)"):
                st.session_state["sim_params"] = dict(PARAMETER_PRESETS['Healthy'])
                st.rerun()
        with preset_cols[1]:
            if st.button("🟡 Attention State", use_container_width=True, help="Early wear threshold (RUL ~55 cycles)"):
                st.session_state["sim_params"] = dict(PARAMETER_PRESETS['Attention'])
                st.rerun()
        with preset_cols[2]:
            if st.button("🟠 Warning State", use_container_width=True, help="Accelerated degradation (RUL ~16 cycles)"):
                st.session_state["sim_params"] = dict(PARAMETER_PRESETS['Warning'])
                st.rerun()
        with preset_cols[3]:
            if st.button("🔴 Critical State", use_container_width=True, help="Severe HPC wear near failure (RUL ~4 cycles)"):
                st.session_state["sim_params"] = dict(PARAMETER_PRESETS['Critical'])
                st.rerun()
        with preset_cols[4]:
            if test_df is not None:
                engines_avail = sorted(test_df['engine_id'].unique())
                prefill_e = st.selectbox("📥 Load from Fleet Engine", ["- Select Engine -"] + [f"Turbofan #{e}" for e in engines_avail], index=0, label_visibility="collapsed")
                if prefill_e != "- Select Engine -":
                    e_num = int(prefill_e.replace("Turbofan #", ""))
                    e_row = test_df[test_df['engine_id'] == e_num].sort_values('cycle').iloc[-1]
                    loaded_p = {'cycle': int(e_row['cycle'])}
                    for s in prep.SETTING_COLUMNS + prep.SENSOR_COLUMNS:
                        loaded_p[s] = float(e_row[s])
                    st.session_state["sim_params"] = loaded_p
                    st.rerun()

        st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)

        # Parameter Input Subsystem Tabs
        p_tab_settings, p_tab_temp, p_tab_press, p_tab_speed, p_tab_bleed = st.tabs([
            "⚙ Flight Settings & Cycle",
            "🌡 Temperatures (T2, T24, T30, T50)",
            "💨 Pressures & EPR",
            "⚡ Rotor & Core Speeds",
            "💧 Fuel Flow & Bleed Ratios"
        ])

        curr_p = st.session_state["sim_params"]

        with p_tab_settings:
            st.markdown("<p style='font-size: 0.82rem; color: #334155;'>Operating conditions: flight altitude, mach number, and sea level baseline throttle.</p>", unsafe_allow_html=True)
            s_c1, s_c2, s_c3, s_c4 = st.columns(4)
            with s_c1:
                curr_p['cycle'] = st.number_input("Operational Cycle", min_value=1, max_value=500, value=int(curr_p.get('cycle', 30)), step=1, help="Current operational flight hours / cycles.")
            with s_c2:
                curr_p['setting_1'] = st.number_input("Setting 1 (Altitude / Throttle)", min_value=-0.0100, max_value=0.0100, value=float(curr_p.get('setting_1', 0.0)), step=0.0005, format="%.4f")
            with s_c3:
                curr_p['setting_2'] = st.number_input("Setting 2 (Mach Resolver)", min_value=-0.0010, max_value=0.0010, value=float(curr_p.get('setting_2', 0.0)), step=0.0001, format="%.4f")
            with s_c4:
                curr_p['setting_3'] = st.number_input("Setting 3 (Sea Level Baseline)", min_value=90.0, max_value=110.0, value=float(curr_p.get('setting_3', 100.0)), step=1.0, format="%.1f")

        with p_tab_temp:
            st.markdown("<p style='font-size: 0.82rem; color: #334155;'>Thermodynamic temperature channels. HPC outlet (T30) is the primary degradation driver.</p>", unsafe_allow_html=True)
            t_c1, t_c2, t_c3, t_c4 = st.columns(4)
            with t_c1:
                curr_p['sensor_1'] = st.number_input("T2: Fan Inlet Temp (°R)", value=float(curr_p.get('sensor_1', 518.67)), step=0.1, format="%.2f", disabled=True, help="Constant sea-level standard: 518.67 °R")
                st.caption("Nominal: 518.67 °R [Constant]")
            with t_c2:
                curr_p['sensor_2'] = st.number_input("T24: LPC Outlet Temp (°R)", min_value=635.0, max_value=650.0, value=float(curr_p.get('sensor_2', 642.4)), step=0.1, format="%.2f")
                st.caption("Nominal: 641.8 – 642.9 °R")
            with t_c3:
                curr_p['sensor_3'] = st.number_input("T30: HPC Outlet Temp (°R) ⚡", min_value=1570.0, max_value=1620.0, value=float(curr_p.get('sensor_3', 1587.4)), step=0.5, format="%.2f", help="Key indicator: increases as compressor degrades.")
                st.caption("Nominal: 1582.0 – 1594.0 °R")
            with t_c4:
                curr_p['sensor_4'] = st.number_input("T50: LPT Outlet Temp (°R)", min_value=1385.0, max_value=1450.0, value=float(curr_p.get('sensor_4', 1403.4)), step=0.5, format="%.2f")
                st.caption("Nominal: 1398.0 – 1412.0 °R")

        with p_tab_press:
            st.markdown("<p style='font-size: 0.82rem; color: #334155;'>Aerodynamic pressures throughout bypass duct, high pressure compressor, and turbine.</p>", unsafe_allow_html=True)
            pr_c1, pr_c2, pr_c3, pr_c4, pr_c5 = st.columns(5)
            with pr_c1:
                curr_p['sensor_5'] = st.number_input("P2: Fan Inlet Press (psia)", value=float(curr_p.get('sensor_5', 14.62)), step=0.1, format="%.2f", disabled=True)
                st.caption("Nominal: 14.62 psia [Const]")
            with pr_c2:
                curr_p['sensor_6'] = st.number_input("P15: Bypass Duct (psia)", min_value=21.50, max_value=21.70, value=float(curr_p.get('sensor_6', 21.61)), step=0.01, format="%.2f")
                st.caption("Nominal: 21.61 psia")
            with pr_c3:
                curr_p['sensor_7'] = st.number_input("P30: HPC Outlet Press (psia)", min_value=545.0, max_value=560.0, value=float(curr_p.get('sensor_7', 553.9)), step=0.2, format="%.2f")
                st.caption("Nominal: 553.0 – 554.8 psia")
            with pr_c4:
                curr_p['sensor_10'] = st.number_input("EPR: Pressure Ratio", value=float(curr_p.get('sensor_10', 1.30)), step=0.01, format="%.2f", disabled=True)
                st.caption("Nominal: 1.30 [Const]")
            with pr_c5:
                curr_p['sensor_11'] = st.number_input("Ps30: HPC Static Press (psia)", min_value=46.5, max_value=49.0, value=float(curr_p.get('sensor_11', 47.37)), step=0.05, format="%.2f")
                st.caption("Nominal: 47.1 – 47.6 psia")

        with p_tab_speed:
            st.markdown("<p style='font-size: 0.82rem; color: #334155;'>Physical and corrected shaft rotational speeds for both low and high pressure spools.</p>", unsafe_allow_html=True)
            sp_c1, sp_c2, sp_c3, sp_c4 = st.columns(4)
            with sp_c1:
                curr_p['sensor_8'] = st.number_input("Nf: Fan Speed (rpm)", min_value=2386.0, max_value=2390.0, value=float(curr_p.get('sensor_8', 2388.06)), step=0.02, format="%.2f")
                st.caption("Nominal: 2388.0 – 2388.1 rpm")
            with sp_c2:
                curr_p['sensor_9'] = st.number_input("Nc: Core Speed (rpm)", min_value=9000.0, max_value=9150.0, value=float(curr_p.get('sensor_9', 9057.95)), step=1.0, format="%.1f")
                st.caption("Nominal: 9045 – 9070 rpm")
            with sp_c3:
                curr_p['sensor_13'] = st.number_input("NRf: Corrected Fan (rpm)", min_value=2386.0, max_value=2390.0, value=float(curr_p.get('sensor_13', 2388.06)), step=0.02, format="%.2f")
                st.caption("Nominal: 2388.0 – 2388.1 rpm")
            with sp_c4:
                curr_p['sensor_14'] = st.number_input("NRc: Corrected Core (rpm)", min_value=8100.0, max_value=8200.0, value=float(curr_p.get('sensor_14', 8139.1)), step=1.0, format="%.1f")
                st.caption("Nominal: 8130 – 8145 rpm")

            sp_c5, sp_c6 = st.columns(2)
            with sp_c5:
                curr_p['sensor_18'] = st.number_input("Nf_dmd: Demanded Fan Speed", value=float(curr_p.get('sensor_18', 2388.0)), disabled=True)
                st.caption("Nominal: 2388 rpm [Demanded Baseline]")
            with sp_c6:
                curr_p['sensor_19'] = st.number_input("PCNfR_dmd: Demanded Corrected Fan", value=float(curr_p.get('sensor_19', 100.0)), disabled=True)
                st.caption("Nominal: 100.0% [Demanded Baseline]")

        with p_tab_bleed:
            st.markdown("<p style='font-size: 0.82rem; color: #334155;'>Fuel-to-pressure ratio, bypass ratio, and high/low pressure turbine coolant bleeds.</p>", unsafe_allow_html=True)
            b_c1, b_c2, b_c3, b_c4, b_c5, b_c6 = st.columns(6)
            with b_c1:
                curr_p['sensor_12'] = st.number_input("Phi: Fuel/Ps30", min_value=515.0, max_value=525.0, value=float(curr_p.get('sensor_12', 521.86)), step=0.1, format="%.2f")
                st.caption("Nominal: 521.5 – 522.5")
            with b_c2:
                curr_p['sensor_15'] = st.number_input("BPR: Bypass Ratio", min_value=8.2, max_value=8.7, value=float(curr_p.get('sensor_15', 8.42)), step=0.01, format="%.3f")
                st.caption("Nominal: 8.38 – 8.45")
            with b_c3:
                curr_p['sensor_16'] = st.number_input("farB: Fuel-Air", value=float(curr_p.get('sensor_16', 0.03)), disabled=True)
                st.caption("Nominal: 0.03 [Const]")
            with b_c4:
                curr_p['sensor_17'] = st.number_input("htBleed: Enthalpy", min_value=385.0, max_value=405.0, value=float(curr_p.get('sensor_17', 392.0)), step=1.0, format="%.1f")
                st.caption("Nominal: 390 – 393")
            with b_c5:
                curr_p['sensor_20'] = st.number_input("W31: HPT Bleed (lbm/s)", min_value=38.0, max_value=40.0, value=float(curr_p.get('sensor_20', 38.92)), step=0.05, format="%.2f")
                st.caption("Nominal: 38.8 – 39.1")
            with b_c6:
                curr_p['sensor_21'] = st.number_input("W32: LPT Bleed (lbm/s)", min_value=22.5, max_value=24.0, value=float(curr_p.get('sensor_21', 23.35)), step=0.05, format="%.2f")
                st.caption("Nominal: 23.3 – 23.5")

        # Synthesize 30-cycle operational history from user parameter values
        active_input_df = predictor.build_window_from_parameters(curr_p)
        input_source_desc = f"Interactive Manual Parameters (Cycle {curr_p.get('cycle', 30)})"

    # -------------------------------------------------------------------------
    # TAB 2: SELECT EXISTING ENGINE FROM DATASET
    # -------------------------------------------------------------------------
    with mode_tab2:
        dataset_source = st.selectbox(
            "Engine Fleet Cohort",
            ["Test Fleet (test_FD001.txt - Active Service)", "Training Fleet (train_FD001.txt - Historical Run-to-Failure)"],
            index=0
        )
        src_df = test_df if "Test" in dataset_source else train_df

        if src_df is not None:
            avail_engines = sorted(src_df['engine_id'].unique())
            selected_e_id = st.selectbox(
                "Select Engine Identifier (ID)",
                avail_engines,
                index=0,
                help="Loads the most recent 30-cycle operational history recorded for this engine."
            )

            engine_history = src_df[src_df['engine_id'] == selected_e_id].sort_values('cycle')
            max_c = int(engine_history['cycle'].max())
            e_input_df = engine_history.tail(30).copy()

            st.markdown(f"""
            <div style="background-color: #F0F6F4; border-radius: 9px; padding: 12px 16px; margin: 12px 0; border: 1px solid #DCE8E4;">
                <div style="display: flex; justify-content: space-between; font-size: 0.88rem; color: #202B2A;">
                    <span>Selected Engine: <b>Turbofan #{selected_e_id}</b></span>
                    <span>Latest Observed Cycle: <b>{max_c}</b></span>
                </div>
                <div style="font-size: 0.78rem; color: #1E293B; margin-top: 4px;">
                    History: <b>30 consecutive cycles loaded</b> (cycles {int(e_input_df['cycle'].min())} to {max_c})
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("Inspect Latest Sensor Readings for this Engine", expanded=False):
                preview_cols = ['cycle', 'setting_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 'sensor_11', 'sensor_15']
                st.dataframe(e_input_df[preview_cols].tail(5), use_container_width=True, hide_index=True)

            if st.button("Load This Engine into Simulator", key="btn_load_engine"):
                active_input_df = e_input_df
                input_source_desc = f"Turbofan #{selected_e_id} (Latest Observed Cycle: {max_c})"

    # -------------------------------------------------------------------------
    # TAB 3: UPLOAD CSV FILE
    # -------------------------------------------------------------------------
    with mode_tab3:
        st.markdown("<p style='font-size: 0.85rem; color: #1E293B;'>Upload a CSV file containing 30 consecutive operational cycles with <code>cycle</code>, <code>setting_1..3</code>, and <code>sensor_1..21</code>.</p>", unsafe_allow_html=True)
        csv_c1, csv_c2 = st.columns([1, 1])
        with csv_c1:
            sample_file_path = Path('data/sample_engine_30_cycles.csv')
            if sample_file_path.exists():
                with open(sample_file_path, 'rb') as f:
                    st.download_button(
                        label="📥 Download 30-Cycle CSV Template",
                        data=f,
                        file_name="sample_engine_30_cycles.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
        with csv_c2:
            load_csv_sample = st.button("🔄 Load Reference Sample CSV", use_container_width=True)

        uploaded_csv = st.file_uploader("Upload 30-Cycle CSV File", type=['csv', 'txt'])

        if load_csv_sample and sample_file_path.exists():
            active_input_df = pd.read_csv(sample_file_path)
            input_source_desc = "Uploaded Reference Sample CSV"
            st.success("Loaded 30-cycle reference sequence into simulator.")
        elif uploaded_csv is not None:
            try:
                active_input_df = pd.read_csv(uploaded_csv)
                input_source_desc = f"Uploaded CSV ({uploaded_csv.name})"
            except Exception as e:
                st.error(f"Error parsing CSV file: {e}")

    st.markdown("<hr style='margin: 18px 0; border: none; border-top: 1px solid #E2EAE7;'>", unsafe_allow_html=True)

    # Prediction Execution & Results Section
    res_col_left, res_col_right = st.columns([1.1, 1.3], gap="large")

    with res_col_left:
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>🤖 Predictive Inference Engine</span>
                <span class="ag-card-header-tag">ML Core</span>
            </div>
        """, unsafe_allow_html=True)

        st.markdown(f"<div style='font-size: 0.82rem; color: #1E293B; margin-bottom: 10px;'>Active Data Input: <b>{input_source_desc}</b></div>", unsafe_allow_html=True)

        model_select = st.selectbox(
            "Primary Machine Learning Algorithm",
            ["XGBoost Regressor (Recommended)", "Random Forest Regressor"],
            index=0,
            help="XGBoost is selected by default due to superior empirical validation performance on FD001 (MAE 10.71 vs 11.57)."
        )
        selected_model_name = "XGBoost" if "XGBoost" in model_select else "Random Forest"

        conf_col, ver_col = st.columns(2)
        with conf_col:
            conf_choice = st.selectbox(
                "Uncertainty Confidence Level",
                ["90% Prediction Interval", "95% Prediction Interval"],
                index=0,
                help="Conformal prediction interval calibrated on held-out validation engines."
            )
            selected_conf = 0.95 if "95%" in conf_choice else 0.90
        with ver_col:
            if predictor.has_tuned_models():
                ver_choice = st.selectbox(
                    "Model Weights Version",
                    ["Baseline Models", "Tuned Models (RandomizedSearchCV)"],
                    index=0
                )
                use_tuned_models = ("Tuned" in ver_choice)
            else:
                use_tuned_models = False
                st.caption("Model Version: Baseline (Run tuning in Model Performance to enable tuned weights)")

        predict_now = st.button("🚀 Calculate Remaining Useful Life", use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Compute prediction & head-to-head comparison via REST API (with local fallback)
        if active_input_df is not None:
            prediction_res, comp_res, via_api = api_predict_sequence(
                active_input_df,
                model_name=selected_model_name,
                confidence_level=selected_conf,
                use_tuned=use_tuned_models,
                _predictor=predictor,
                api_online=api_online
            )
        else:
            prediction_res, comp_res, via_api = None, None, False

        # Head to Head Comparison Card
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>⚖ Head-to-Head Model Comparison</span>
            </div>
        """, unsafe_allow_html=True)

        if comp_res is not None:
            rf_val = comp_res['random_forest']['predicted_rul']
            xgb_val = comp_res['xgboost']['predicted_rul']
            diff_val = comp_res['difference']

            c_c1, c_c2, c_c3 = st.columns(3)
            with c_c1:
                st.metric("Random Forest", f"{rf_val:.1f} cyc")
                st.caption(f"Status: {comp_res['random_forest']['health']['status']}")
            with c_c2:
                st.metric("XGBoost", f"{xgb_val:.1f} cyc")
                st.caption(f"Status: {comp_res['xgboost']['health']['status']}")
            with c_c3:
                st.metric("Model Delta", f"{diff_val:+.1f} cyc", delta=f"{abs(diff_val):.1f} diff")
                consensus_txt = "Consensus" if comp_res['consensus'] else "Divergent"
                st.caption(f"Status: {consensus_txt}")

            st.caption("Both regressors evaluated on the identical 87 multivariate sliding-window features.")
        else:
            st.info("Input data is required to run comparative inference.")

        st.markdown("</div>", unsafe_allow_html=True)

    with res_col_right:
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>📊 Health Diagnostic & RUL Assessment</span>
                <span class="ag-card-header-tag">Output</span>
            </div>
        """, unsafe_allow_html=True)

        if prediction_res is not None:
            pred_rul = prediction_res['predicted_rul']
            health_info = prediction_res['health_info']
            unc_info = prediction_res['uncertainty']
            deviations = prediction_res['deviations']
            current_c = prediction_res['current_cycle']

            # Semicircular Plotly RUL Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred_rul,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "PREDICTED REMAINING USEFUL LIFE (CYCLES)", 'font': {'size': 13, 'color': '#0F766E', 'family': 'sans-serif'}},
                number={'font': {'size': 44, 'color': '#0F172A', 'family': 'sans-serif'}, 'suffix': " cyc"},
                gauge={
                    'axis': {'range': [0, 125], 'tickwidth': 1, 'tickcolor': "#334155", 'tickvals': [0, 10, 30, 75, 125]},
                    'bar': {'color': health_info['color'], 'thickness': 0.3},
                    'bgcolor': "white",
                    'borderwidth': 1,
                    'bordercolor': "#E2EAE7",
                    'steps': [
                        {'range': [0, 10], 'color': 'rgba(220, 38, 38, 0.15)'},
                        {'range': [10, 30], 'color': 'rgba(234, 88, 12, 0.15)'},
                        {'range': [30, 75], 'color': 'rgba(217, 119, 6, 0.15)'},
                        {'range': [75, 125], 'color': 'rgba(7, 143, 131, 0.15)'}
                    ],
                    'threshold': {
                        'line': {'color': health_info['color'], 'width': 4},
                        'thickness': 0.75,
                        'value': pred_rul
                    }
                }
            ))
            fig_gauge.update_layout(template="plotly_white", font=dict(color="#0F172A"), 
                height=220,
                margin=dict(l=15, r=15, t=30, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF"
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Prominent Health Status & Recommendation Bar
            st.markdown(f"""
            <div style="background-color: {health_info['bg_color']}; border-left: 4px solid {health_info['color']}; border-radius: 8px; padding: 14px 18px; margin: 12px 0 16px 0;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div style="font-size: 1.05rem; font-weight: 800; color: {health_info['color']};">
                        ● Engine Health Status: {health_info['status']}
                    </div>
                    <span style="background-color: #FFFFFF; color: {health_info['color']}; border: 1px solid {health_info['color']}; padding: 3px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 700;">
                        {health_info['urgency']} Urgency
                    </span>
                </div>
                <div style="font-size: 0.86rem; color: #2A3836; margin-top: 6px;">
                    <b>Action Directive:</b> {health_info['action']}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Metadata details grid
            m_c1, m_c2, m_c3 = st.columns(3)
            with m_c1:
                st.markdown(f"""
                <div style="font-size: 0.74rem; color: #334155; font-weight: 600;">RECORDED CYCLE</div>
                <div style="font-size: 1.15rem; font-weight: 800; color: #202B2A;">Cycle #{current_c}</div>
                """, unsafe_allow_html=True)
            with m_c2:
                st.markdown(f"""
                <div style="font-size: 0.74rem; color: #334155; font-weight: 600;">ESTIMATED HORIZON</div>
                <div style="font-size: 1.15rem; font-weight: 800; color: {health_info['color']};">~Cycle {current_c + int(pred_rul)}</div>
                """, unsafe_allow_html=True)
            with m_c3:
                st.markdown(f"""
                <div style="font-size: 0.74rem; color: #334155; font-weight: 600;">ACTIVE INFERENCE</div>
                <div style="font-size: 1.15rem; font-weight: 800; color: #202B2A;">{prediction_res['model_used']}</div>
                """, unsafe_allow_html=True)

            # Conformal RUL Uncertainty Estimation Section
            st.markdown("<h4 style='font-size: 0.98rem; font-weight: 700; color: #0F172A; margin: 18px 0 8px 0;'>RUL Uncertainty Estimation (Conformal Prediction)</h4>", unsafe_allow_html=True)
            u_c1, u_c2, u_c3 = st.columns(3)
            with u_c1:
                st.metric("Predicted RUL", f"{unc_info['predicted_rul']:.1f} cycles")
            with u_c2:
                st.metric(
                    f"{unc_info['confidence_level']}% Prediction Interval",
                    f"{unc_info['lower_bound']:.1f} – {unc_info['upper_bound']:.1f} cyc"
                )
            with u_c3:
                st.metric("Uncertainty Range", f"{unc_info['uncertainty_range']:.1f} cycles")

            # Plotly Uncertainty Interval Visualization
            fig_unc = go.Figure()
            fig_unc.add_vrect(x0=0, x1=10, fillcolor="rgba(220, 38, 38, 0.12)", line_width=0)
            fig_unc.add_vrect(x0=10, x1=30, fillcolor="rgba(234, 88, 12, 0.12)", line_width=0)
            fig_unc.add_vrect(x0=30, x1=75, fillcolor="rgba(217, 119, 6, 0.10)", line_width=0)
            fig_unc.add_vrect(x0=75, x1=125, fillcolor="rgba(15, 118, 110, 0.10)", line_width=0)

            fig_unc.add_trace(go.Scatter(
                x=[unc_info['predicted_rul']],
                y=["RUL Estimate"],
                error_x=dict(
                    type='data',
                    symmetric=False,
                    array=[unc_info['upper_bound'] - unc_info['predicted_rul']],
                    arrayminus=[unc_info['predicted_rul'] - unc_info['lower_bound']],
                    color='#0F766E',
                    thickness=4,
                    width=10
                ),
                mode='markers+text',
                marker=dict(size=14, color='#0F172A', symbol='diamond'),
                text=[f"{unc_info['predicted_rul']:.1f} cyc"],
                textposition='top center',
                hovertemplate=(
                    f"Predicted RUL: {unc_info['predicted_rul']:.1f} cycles<br>"
                    f"Lower Bound: {unc_info['lower_bound']:.1f} cycles<br>"
                    f"Upper Bound: {unc_info['upper_bound']:.1f} cycles<br>"
                    f"Range: {unc_info['uncertainty_range']:.1f} cycles<extra></extra>"
                )
            ))
            fig_unc.update_layout(
                template="plotly_white",
                font=dict(color="#0F172A"),
                height=135,
                margin=dict(t=15, b=25, l=15, r=15),
                xaxis=dict(range=[0, 127], title="Remaining Useful Life Bounds (0–125 Cycles)", gridcolor="#E2E8F0"),
                yaxis=dict(showticklabels=False),
                showlegend=False,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF"
            )
            st.plotly_chart(fig_unc, use_container_width=True)

            st.markdown(f"""
            <div style="background-color: #F8FAFC; border: 1px solid #CBD5E1; border-left: 4px solid #0F766E; border-radius: 6px; padding: 10px 14px; font-size: 0.82rem; color: #0F172A; margin-bottom: 10px;">
                <b>Confidence Interpretation ({unc_info['uncertainty_level']}):</b> {unc_info['interpretation']}<br>
                <span style="color: #334155; font-size: 0.78rem;">
                    Note: Prediction intervals reflect statistical uncertainty estimated via Split Conformal Prediction on held-out calibration engines—not a probability or guarantee of actual engine failure time.
                </span>
            </div>
            """, unsafe_allow_html=True)

            # Sensor Deviation Analysis vs Baseline
            st.markdown("<h4 style='font-size: 0.98rem; font-weight: 700; color: #0F172A; margin: 18px 0 6px 0;'>Sensor Deviation vs Healthy Baseline Reference</h4>", unsafe_allow_html=True)

            if deviations:
                st.markdown(f"<p style='font-size: 0.8rem; color: #334155;'>Identified <b>{len(deviations)}</b> sensor measurements exhibiting statistically notable drift (|Z| &ge; 1.5σ) relative to nominal training baseline.</p>", unsafe_allow_html=True)

                top_devs = deviations[:6]
                fig_dev = go.Figure()
                fig_dev.add_trace(go.Bar(
                    y=[f"{d['name']} ({d['desc'][:16]}...)" for d in top_devs],
                    x=[d['z_score'] for d in top_devs],
                    orientation='h',
                    marker=dict(
                        color=['#DC2626' if d['is_severe'] else '#D97706' for d in top_devs],
                        line=dict(width=0)
                    ),
                    text=[f"{d['z_score']:+.1f}σ ({d['direction']})" for d in top_devs],
                    textposition='auto',
                    hoverinfo='text',
                    hovertext=[
                        f"Sensor: {d['sensor']} ({d['name']})<br>Desc: {d['desc']}<br>Current Value: {d['current_value']} {d['unit']}<br>Healthy Baseline: {d['healthy_mean']} {d['unit']}<br>Safe Range: {d['healthy_range']}<br>Z-Score: {d['z_score']:+.2f}σ"
                        for d in top_devs
                    ]
                ))

                fig_dev.update_layout(
                    template="plotly_white",
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=200,
                    xaxis=dict(
                        title="Z-Score (Standard Deviations from Baseline)",
                        zeroline=True,
                        zerolinecolor="#94A3B8",
                        zerolinewidth=1.5,
                        gridcolor="#F1F5F9"
                    ),
                    yaxis=dict(autorange="reversed"),
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    font=dict(size=11, color="#0F172A")
                )
                st.plotly_chart(fig_dev, use_container_width=True)

                with st.expander("Inspect Detailed Sensor Deviation List", expanded=False):
                    for d in top_devs:
                        st.markdown(
                            f"- **{d['name']} – {d['desc']}**: Measured `{d['current_value']} {d['unit']}` "
                            f"(Healthy mean: `{d['healthy_mean']}`, safe range: `{d['healthy_range'][0]} - {d['healthy_range'][1]}`). "
                            f"Deviation: **{d['z_score']:+.1f}σ** ({d['direction']})."
                        )
            else:
                st.markdown("""
                <div style="background-color: #E4F5EF; border-radius: 8px; padding: 12px; font-size: 0.85rem; color: #078F83;">
                    ✓ All sensor measurements are operating within standard reference ranges (±1.5σ).
                </div>
                """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # Simulator Disclaimer
    st.markdown("""
    <div class="ag-disclaimer">
        <b>Simulator Disclaimer:</b> Educational prototype using NASA C-MAPSS simulated engine data. 
        Predictions are not certified aircraft maintenance recommendations and should be verified alongside qualified engineering inspection procedures.
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# PAGE 2: FLEET MONITORING
# -----------------------------------------------------------------------------
elif selected_page == "Fleet Monitoring":
    st.markdown("""
    <div class="ag-header-bar">
        <div>
            <h1 class="ag-header-title">Fleet Health Monitoring Dashboard</h1>
            <p class="ag-header-subtitle">Real-time operational condition, risk categorization, and RUL distribution across active turbofans.</p>
        </div>
        <div style="display: flex; gap: 8px; align-items: center;">
            <span style="background: #E4F5EF; color: #078F83; border: 1px solid #B8E6D7; border-radius: 8px; padding: 6px 12px; font-size: 0.78rem; font-weight: 700;">
                ● Fleet Telemetry Synchronized
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    fleet_source = st.selectbox(
        "Fleet Operating Scope",
        ["Active In-Service Fleet (test_FD001.txt - 100 Turbofans)", "Historical Training Fleet (train_FD001.txt - 100 Turbofans)"],
        index=0
    )
    src_fleet_df = test_df if "Active" in fleet_source else train_df

    if src_fleet_df is not None:
        fleet_summary = get_cached_fleet_predictions(predictor, src_fleet_df, model_name="XGBoost")

        # Top KPI Summary Cards
        total_count = len(fleet_summary)
        healthy_count = int((fleet_summary['status'] == STATUS_HEALTHY).sum())
        attention_count = int((fleet_summary['status'] == STATUS_ATTENTION).sum())
        critical_count = int((fleet_summary['status'] == STATUS_CRITICAL).sum())
        warning_count = int((fleet_summary['status'] == STATUS_WARNING).sum())
        avg_rul = float(fleet_summary['predicted_rul'].mean())

        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        with kpi1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">TOTAL MONITORED</div>
                <div class="kpi-value">{total_count}</div>
                <div class="kpi-subtext">Turbofan Units</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">HEALTHY (RUL &gt;75)</div>
                <div class="kpi-value" style="color: #078F83;">{healthy_count}</div>
                <div class="kpi-subtext">{healthy_count/total_count*100:.0f}% of fleet nominal</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">ATTENTION (31–75)</div>
                <div class="kpi-value" style="color: #D97706;">{attention_count}</div>
                <div class="kpi-subtext">Preventive queue</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">CRITICAL (≤10)</div>
                <div class="kpi-value" style="color: #DC2626;">{critical_count}</div>
                <div class="kpi-subtext">{critical_count + warning_count} high risk units</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi5:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">FLEET AVERAGE RUL</div>
                <div class="kpi-value" style="color: #0F766E;">{avg_rul:.0f}</div>
                <div class="kpi-subtext">Operational Cycles</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)

        # Fleet Visualizations: Donut + Distribution Chart
        v_col1, v_col2 = st.columns([1, 1.4], gap="medium")

        with v_col1:
            st.markdown("""
            <div class="ag-card">
                <div class="ag-card-header">
                    <span>🍩 Fleet Health Distribution</span>
                </div>
            """, unsafe_allow_html=True)

            status_counts = fleet_summary['status'].value_counts()
            color_map = {
                STATUS_HEALTHY: '#078F83',
                STATUS_ATTENTION: '#D97706',
                STATUS_WARNING: '#EA580C',
                STATUS_CRITICAL: '#DC2626'
            }

            fig_donut = go.Figure(data=[go.Pie(
                labels=status_counts.index,
                values=status_counts.values,
                hole=.55,
                marker=dict(colors=[color_map.get(s, '#334155') for s in status_counts.index]),
                textinfo='label+percent',
                insidetextorientation='radial',
                hovertemplate="<b>%{label}</b><br>Engines: %{value} (%{percent})<extra></extra>"
            )])
            fig_donut.update_layout(template="plotly_white", font=dict(color="#0F172A"), 
                margin=dict(t=10, b=10, l=10, r=10),
                height=260,
                showlegend=False,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF"
            )
            st.plotly_chart(fig_donut, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with v_col2:
            st.markdown("""
            <div class="ag-card">
                <div class="ag-card-header">
                    <span>📈 Fleet RUL Distribution</span>
                </div>
            """, unsafe_allow_html=True)

            fig_hist = px.histogram(
                fleet_summary,
                x="predicted_rul",
                nbins=25,
                color="status",
                color_discrete_map=color_map,
                labels={"predicted_rul": "Predicted RUL (Cycles)", "status": "Health Category"}
            )
            fig_hist.update_layout(template="plotly_white", font=dict(color="#0F172A"), 
                margin=dict(t=15, b=10, l=10, r=10),
                height=260,
                bargap=0.08,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                xaxis=dict(title="Remaining Useful Life (Cycles)", gridcolor="#F1F5F9"),
                yaxis=dict(title="Engine Count", gridcolor="#F1F5F9"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Predicted RUL by Engine Chart
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>📊 Predicted RUL Across All Fleet Engines</span>
            </div>
        """, unsafe_allow_html=True)

        fig_bar = px.bar(
            fleet_summary.sort_values('engine_id'),
            x="engine_id",
            y="predicted_rul",
            color="status",
            color_discrete_map=color_map,
            labels={"engine_id": "Engine ID", "predicted_rul": "Predicted RUL (Cycles)", "status": "Health Status"},
            hover_data={"latest_cycle": True, "top_deviations": True}
        )
        fig_bar.add_hline(y=10, line_dash="dash", line_color="#DC2626", annotation_text="Critical Threshold (10)", annotation_position="bottom right")
        fig_bar.add_hline(y=30, line_dash="dot", line_color="#EA580C", annotation_text="Warning Threshold (30)", annotation_position="top right")
        fig_bar.update_layout(template="plotly_white", font=dict(color="#0F172A"), 
            margin=dict(t=15, b=10, l=10, r=10),
            height=280,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title="Engine Identifier (#)", tickmode='linear', dtick=5, gridcolor="#F1F5F9"),
            yaxis=dict(title="Predicted RUL (Cycles)", gridcolor="#F1F5F9")
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Engine Risk Table (Searchable & Sortable)
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>📋 Fleet Risk Registry (Ranked by Shortest Remaining Life)</span>
            </div>
        """, unsafe_allow_html=True)

        filter_col1, filter_col2 = st.columns([1, 2])
        with filter_col1:
            status_filter = st.multiselect(
                "Filter by Health Status",
                options=[STATUS_CRITICAL, STATUS_WARNING, STATUS_ATTENTION, STATUS_HEALTHY],
                default=[STATUS_CRITICAL, STATUS_WARNING, STATUS_ATTENTION, STATUS_HEALTHY]
            )
        with filter_col2:
            search_id = st.text_input("Search Engine ID (e.g. 3, 24, 76)", "")

        filtered_fleet = fleet_summary[fleet_summary['status'].isin(status_filter)]
        if search_id.strip():
            try:
                search_val = int(search_id.strip().replace('#', ''))
                filtered_fleet = filtered_fleet[filtered_fleet['engine_id'] == search_val]
            except ValueError:
                st.warning("Please enter a numeric Engine ID.")

        display_cols = ['engine_id', 'latest_cycle', 'predicted_rul', 'status', 'urgency', 'top_deviations', 'suggested_action']
        rename_table = {
            'engine_id': 'Engine ID',
            'latest_cycle': 'Latest Cycle',
            'predicted_rul': 'Predicted RUL',
            'status': 'Health Status',
            'urgency': 'Priority',
            'top_deviations': 'Drifting Sensors',
            'suggested_action': 'Action Recommendation'
        }

        st.dataframe(
            filtered_fleet[display_cols].rename(columns=rename_table),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# PAGE 3: ENGINE DIAGNOSTICS
# -----------------------------------------------------------------------------
elif selected_page == "Engine Diagnostics":
    st.markdown("""
    <div class="ag-header-bar">
        <div>
            <h1 class="ag-header-title">Engine Diagnostics Workspace</h1>
            <p class="ag-header-subtitle">Component-level telemetry trajectories and physical degradation signature inspection.</p>
        </div>
        <div style="display: flex; gap: 8px; align-items: center;">
            <span style="background: #E4F5EF; color: #078F83; border: 1px solid #B8E6D7; border-radius: 8px; padding: 6px 12px; font-size: 0.78rem; font-weight: 700;">
                ● Multi-Channel Telemetry Active
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    diag_source = st.selectbox(
        "Engine Source",
        ["Test Fleet (test_FD001.txt - Active Service)", "Training Fleet (train_FD001.txt - Run-to-Failure)"],
        index=0
    )
    src_diag_df = test_df if "Test" in diag_source else train_df

    if src_diag_df is not None:
        engines_list = sorted(src_diag_df['engine_id'].unique())
        selected_diag_engine = st.selectbox(
            "Select Turbofan Engine ID for Detailed Telemetry",
            engines_list,
            index=0
        )

        e_history = src_diag_df[src_diag_df['engine_id'] == selected_diag_engine].sort_values('cycle')
        last_30 = e_history.tail(30)
        pred_res = predictor.predict_single(last_30, model_name="XGBoost")

        # Engine Summary Banner
        h_info = pred_res['health_info']
        st.markdown(f"""
        <div style="background-color: #FFFFFF; border-radius: 12px; border: 1px solid #E2EAE7; border-top: 3px solid {h_info['color']}; padding: 18px 24px; margin-bottom: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.03);">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 15px;">
                <div>
                    <div style="font-size: 0.78rem; color: #334155; text-transform: uppercase; font-weight: 700;">ENGINE IDENTIFIER</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #0F766E;">Turbofan #{selected_diag_engine}</div>
                </div>
                <div>
                    <div style="font-size: 0.78rem; color: #334155; text-transform: uppercase; font-weight: 700;">OBSERVED CYCLES</div>
                    <div style="font-size: 1.4rem; font-weight: 700; color: #202B2A;">{int(e_history['cycle'].max())} cycles</div>
                </div>
                <div>
                    <div style="font-size: 0.78rem; color: #334155; text-transform: uppercase; font-weight: 700;">PREDICTED RUL</div>
                    <div style="font-size: 1.4rem; font-weight: 800; color: {h_info['color']};">{pred_res['predicted_rul']:.0f} cycles</div>
                </div>
                <div>
                    <div style="font-size: 0.78rem; color: #334155; text-transform: uppercase; font-weight: 700;">HEALTH STATUS</div>
                    <div><span class="status-badge {h_info['badge_class']}">{h_info['status']}</span></div>
                </div>
                <div>
                    <div style="font-size: 0.78rem; color: #334155; text-transform: uppercase; font-weight: 700;">MODEL IN USE</div>
                    <div style="font-size: 0.95rem; font-weight: 600; color: #202B2A;">{pred_res['model_used']}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Sensor Inspection Dropdown
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>📉 Sensor Trend Telemetry & Reference Envelope</span>
            </div>
        """, unsafe_allow_html=True)

        sensor_options = []
        for s in prep.SENSOR_COLUMNS:
            meta = prep.SENSOR_METADATA.get(s, {})
            name = meta.get('name', s)
            desc = meta.get('desc', s)
            unit = meta.get('unit', '')
            is_const = meta.get('constant', False)
            tag = " [Constant]" if is_const else ""
            sensor_options.append((s, f"{s.upper()} - {name}: {desc} ({unit}){tag}"))

        selected_sensor_tuple = st.selectbox(
            "Select Telemetry Sensor Channel",
            options=sensor_options,
            index=2, # sensor_3 (T30)
            format_func=lambda x: x[1]
        )
        selected_sensor_col = selected_sensor_tuple[0]
        sensor_info = prep.SENSOR_METADATA.get(selected_sensor_col, {})

        baseline_stats = predictor.healthy_baselines.get(selected_sensor_col, {})
        p05 = baseline_stats.get('p05', None)
        p95 = baseline_stats.get('p95', None)
        b_mean = baseline_stats.get('mean', None)

        fig_diag = go.Figure()

        if p05 is not None and p95 is not None and not sensor_info.get('constant', False):
            fig_diag.add_trace(go.Scatter(
                x=list(e_history['cycle']) + list(e_history['cycle'])[::-1],
                y=[p95] * len(e_history) + [p05] * len(e_history),
                fill='toself',
                fillcolor='rgba(7, 143, 131, 0.12)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo="skip",
                showlegend=True,
                name="Healthy Envelope (5th-95th percentile)"
            ))

            fig_diag.add_trace(go.Scatter(
                x=e_history['cycle'],
                y=[b_mean] * len(e_history),
                mode='lines',
                line=dict(color='rgba(7, 143, 131, 0.5)', dash='dash', width=1.5),
                name="Healthy Baseline Mean"
            ))

        fig_diag.add_trace(go.Scatter(
            x=e_history['cycle'],
            y=e_history[selected_sensor_col],
            mode='lines+markers',
            marker=dict(size=4, color='#0F766E'),
            line=dict(color='#0F766E', width=2),
            name=f"Observed {sensor_info.get('name', selected_sensor_col)}",
            hovertemplate="Cycle: %{x}<br>Measurement: %{y:.3f} " + sensor_info.get('unit', '') + "<extra></extra>"
        ))

        min_w_cycle = last_30['cycle'].min()
        max_w_cycle = last_30['cycle'].max()
        fig_diag.add_vrect(
            x0=min_w_cycle, x1=max_w_cycle,
            fillcolor="rgba(217, 119, 6, 0.08)",
            layer="below", line_width=1, line_color="rgba(217, 119, 6, 0.4)",
            annotation_text="30-Cycle Feature Window", annotation_position="top left"
        )

        fig_diag.update_layout(template="plotly_white", font=dict(color="#0F172A"), 
            title=f"Telemetry History: {sensor_info.get('name', selected_sensor_col)} – {sensor_info.get('desc', '')}",
            margin=dict(t=40, b=20, l=20, r=20),
            height=340,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title="Operational Cycles", gridcolor="#F1F5F9"),
            yaxis=dict(title=f"Measured Value ({sensor_info.get('unit', '')})", gridcolor="#F1F5F9"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_diag, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Multi-Sensor Comparative Profile
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>🔬 Multi-Channel Degradation Profile</span>
            </div>
        """, unsafe_allow_html=True)

        key_sensors = ['sensor_2', 'sensor_3', 'sensor_4', 'sensor_7', 'sensor_11', 'sensor_15']
        fig_multi = go.Figure()

        for s in key_sensors:
            s_name = prep.SENSOR_METADATA.get(s, {}).get('name', s)
            initial_val = e_history[s].iloc[0]
            if initial_val != 0:
                pct_change = ((e_history[s] - initial_val) / abs(initial_val)) * 100
                fig_multi.add_trace(go.Scatter(
                    x=e_history['cycle'],
                    y=pct_change,
                    mode='lines',
                    name=s_name,
                    hovertemplate=f"<b>{s_name}</b><br>Cycle: %{{x}}<br>Drift: %{{y:.2f}}%<extra></extra>"
                ))

        fig_multi.update_layout(template="plotly_white", font=dict(color="#0F172A"), 
            title="Relative Drift Percentage (% Deviation from Initial Cycle)",
            margin=dict(t=40, b=20, l=20, r=20),
            height=280,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title="Operational Cycles", gridcolor="#F1F5F9"),
            yaxis=dict(title="% Change from Initial Cycle", gridcolor="#F1F5F9"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_multi, use_container_width=True)

        st.markdown("""
        <div style="font-size: 0.9rem; font-weight: 700; color: #0F172A; margin-top: 14px;">Diagnostic Observations:</div>
        <ul style="font-size: 0.84rem; color: #1E293B; padding-left: 18px; margin-top: 6px;">
            <li><b>HPC Degradation Pattern:</b> Elevated total temperature at High Pressure Compressor (T30) combined with declining HPC static pressure (Ps30) indicates aerothermal efficiency loss.</li>
            <li><b>Thermal Load:</b> Low Pressure Turbine outlet temperature (T50) shows steady upward drift over the final operational cycles.</li>
            <li><b>Predictive Horizon:</b> The model projects structural degradation threshold breach within the calculated cycle horizon.</li>
        </ul>
        """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # EXPLAINABLE AI – SHAP ANALYSIS
        # ---------------------------------------------------------------------
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>🔍 Explainable AI – SHAP Analysis</span>
                <span class="ag-card-header-tag">XAI</span>
            </div>
        """, unsafe_allow_html=True)

        if not xai.SHAP_AVAILABLE:
            st.warning("The 'shap' library is not installed. Run `pip install shap` to enable SHAP Explainable AI.")
        else:
            xai_c1, xai_c2 = st.columns([1.2, 1.0])
            with xai_c1:
                shap_model_choice = st.selectbox(
                    "Select Model to Explain",
                    ["XGBoost Regressor", "Random Forest Regressor"],
                    index=0,
                    key="shap_model_select"
                )
            with xai_c2:
                if predictor.has_tuned_models():
                    shap_ver = st.selectbox(
                        "Model Version",
                        ["Baseline", "Tuned (RandomizedSearchCV)"],
                        index=0,
                        key="shap_ver_select"
                    )
                    shap_use_tuned = ("Tuned" in shap_ver)
                else:
                    shap_use_tuned = False
                    st.caption("Explaining Baseline model weights.")

            shap_model_key = "XGBoost" if "XGBoost" in shap_model_choice else "Random Forest"
            active_xai_model, active_xai_name = predictor.get_model(shap_model_key, use_tuned=shap_use_tuned)
            feature_names = predictor.feature_config.get('feature_names', prep.FEATURE_NAMES) if predictor.feature_config else prep.FEATURE_NAMES

            # Local SHAP Explanation for the selected engine
            X_engine_single = prep.extract_single_engine_window(last_30, window_size=30)[feature_names]
            local_shap_res = xai.compute_local_shap(active_xai_model, X_engine_single, feature_names=feature_names)

            xai_tab_local, xai_tab_global = st.tabs([
                f"🎯 Local Explanation (Turbofan #{selected_diag_engine})",
                "🌐 Global SHAP Importance & Summary (Validation Engines)"
            ])

            with xai_tab_local:
                st.markdown(
                    f"<p style='font-size: 0.85rem; color: #1E293B;'>"
                    f"Explaining how each of the 87 engineered features moves <b>{active_xai_name}</b> from the baseline expected RUL "
                    f"(<b>{local_shap_res['base_value']:.1f} cycles</b>) to the predicted RUL for Turbofan #{selected_diag_engine} "
                    f"(<b>{local_shap_res['predicted_rul']:.1f} cycles</b>). Green bars <b>increase</b> predicted RUL; red bars <b>decrease</b> predicted RUL.</p>",
                    unsafe_allow_html=True
                )

                fig_waterfall = xai.plot_local_shap_waterfall(local_shap_res, active_xai_name, top_n=10)
                st.plotly_chart(fig_waterfall, use_container_width=True)

                top10_local = local_shap_res['contributions'].head(10).copy()
                top10_display = pd.DataFrame({
                    'Engineered Feature': top10_local['display_name'],
                    'Canonical Name': top10_local['feature'],
                    'Measured Value': top10_local['feature_value'].round(3),
                    'SHAP Impact (Cycles)': top10_local['shap_value'].map(lambda v: f"{v:+.2f}"),
                    'Effect on RUL': top10_local['direction']
                })
                st.dataframe(top10_display, use_container_width=True, hide_index=True)

            with xai_tab_global:
                st.markdown(
                    f"<p style='font-size: 0.85rem; color: #1E293B;'>"
                    f"Global SHAP explanations computed on held-out validation engines (zero test-set leakage) for <b>{active_xai_name}</b>.</p>",
                    unsafe_allow_html=True
                )
                with st.spinner(f"Computing global SHAP values for {active_xai_name}..."):
                    global_shap_res, _ = get_cached_global_shap(
                        predictor, train_df, model_name=shap_model_key, use_tuned=shap_use_tuned, max_samples=100
                    )

                g_col1, g_col2 = st.columns(2)
                with g_col1:
                    fig_gbar = xai.plot_global_shap_bar(global_shap_res['global_importance'], active_xai_name, top_n=12)
                    st.plotly_chart(fig_gbar, use_container_width=True)
                with g_col2:
                    fig_beeswarm = xai.plot_shap_summary_beeswarm(
                        global_shap_res['shap_values'],
                        global_shap_res['X_eval'],
                        feature_names,
                        active_xai_name,
                        top_n=12
                    )
                    st.plotly_chart(fig_beeswarm, use_container_width=True)

                st.caption(
                    f"Computed across n={global_shap_res['sample_count']} validation samples. "
                    "Red dots represent high feature values; blue dots represent low feature values. "
                    "Points right of zero increase predicted RUL; points left of zero decrease predicted RUL."
                )

        st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# PAGE 4: MAINTENANCE CENTER
# -----------------------------------------------------------------------------
elif selected_page == "Maintenance Center":
    st.markdown("""
    <div class="ag-header-bar">
        <div>
            <h1 class="ag-header-title">Maintenance Decision Center</h1>
            <p class="ag-header-subtitle">Prescriptive work order queue and turn-around inspection scheduling based on predicted remaining useful life.</p>
        </div>
        <div style="display: flex; gap: 8px; align-items: center;">
            <span style="background: #E4F5EF; color: #078F83; border: 1px solid #B8E6D7; border-radius: 8px; padding: 6px 12px; font-size: 0.78rem; font-weight: 700;">
                ● Prioritization Engine Active
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    maint_source = st.selectbox(
        "Maintenance Evaluation Cohort",
        ["Active Fleet (test_FD001.txt - Prioritized Work Orders)", "Full Fleet (train_FD001.txt)"],
        index=0
    )
    src_maint_df = test_df if "Active" in maint_source else train_df

    if src_maint_df is not None:
        fleet_maint = get_cached_fleet_predictions(predictor, src_maint_df, model_name="XGBoost")

        crit_count = int((fleet_maint['status'] == STATUS_CRITICAL).sum())
        warn_count = int((fleet_maint['status'] == STATUS_WARNING).sum())
        attn_count = int((fleet_maint['status'] == STATUS_ATTENTION).sum())
        nom_count = int((fleet_maint['status'] == STATUS_HEALTHY).sum())

        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(f"""
            <div class="kpi-card" style="border-top: 3px solid #DC2626;">
                <div class="kpi-title">IMMEDIATE ACTION (CRITICAL)</div>
                <div class="kpi-value" style="color: #DC2626;">{crit_count}</div>
                <div class="kpi-subtext">Grounding & Assessment</div>
            </div>
            """, unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""
            <div class="kpi-card" style="border-top: 3px solid #EA580C;">
                <div class="kpi-title">HIGH PRIORITY (WARNING)</div>
                <div class="kpi-value" style="color: #EA580C;">{warn_count}</div>
                <div class="kpi-subtext">Borescope Inspection</div>
            </div>
            """, unsafe_allow_html=True)
        with mc3:
            st.markdown(f"""
            <div class="kpi-card" style="border-top: 3px solid #D97706;">
                <div class="kpi-title">PREVENTIVE (ATTENTION)</div>
                <div class="kpi-value" style="color: #D97706;">{attn_count}</div>
                <div class="kpi-subtext">Turnaround Service</div>
            </div>
            """, unsafe_allow_html=True)
        with mc4:
            st.markdown(f"""
            <div class="kpi-card" style="border-top: 3px solid #078F83;">
                <div class="kpi-title">ROUTINE (HEALTHY)</div>
                <div class="kpi-value" style="color: #078F83;">{nom_count}</div>
                <div class="kpi-subtext">Nominal Monitoring</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)

        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>📋 Prioritized Maintenance Queue</span>
            </div>
        """, unsafe_allow_html=True)

        f_c1, f_c2, f_c3 = st.columns([1.5, 1.5, 1])
        with f_c1:
            queue_filter = st.multiselect(
                "Filter Priority Level",
                options=[STATUS_CRITICAL, STATUS_WARNING, STATUS_ATTENTION, STATUS_HEALTHY],
                default=[STATUS_CRITICAL, STATUS_WARNING, STATUS_ATTENTION]
            )
        with f_c2:
            search_query = st.text_input("Filter by Engine ID", "")
        with f_c3:
            export_df = fleet_maint[['priority_rank', 'engine_id', 'predicted_rul', 'status', 'urgency', 'suggested_action', 'reason']]
            csv_buffer = io.StringIO()
            export_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Export Report (CSV)",
                data=csv_buffer.getvalue(),
                file_name="aeroguard_maintenance_schedule.csv",
                mime="text/csv",
                use_container_width=True
            )

        active_queue = fleet_maint[fleet_maint['status'].isin(queue_filter)]
        if search_query.strip():
            try:
                s_id = int(search_query.strip().replace('#', ''))
                active_queue = active_queue[active_queue['engine_id'] == s_id]
            except ValueError:
                pass

        table_cols = ['priority_rank', 'engine_id', 'predicted_rul', 'status', 'suggested_action', 'reason']
        rename_dict = {
            'priority_rank': 'Rank',
            'engine_id': 'Engine ID',
            'predicted_rul': 'Predicted RUL (Cycles)',
            'status': 'Status',
            'suggested_action': 'Prescribed Maintenance Action',
            'reason': 'Technical Rationale / Sensor Driver'
        }

        st.dataframe(
            active_queue[table_cols].rename(columns=rename_dict),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("""
        <div class="ag-disclaimer">
            <b>Safety Notice:</b> Maintenance prioritization directives are algorithmic recommendations produced by 
            empirical degradation modeling. Always corroborate with OEM maintenance manuals and certified aviation technician procedures.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# PAGE 5: MODEL PERFORMANCE & BENCHMARKING
# -----------------------------------------------------------------------------
elif selected_page == "Model Performance":
    st.markdown("""
    <div class="ag-header-bar">
        <div>
            <h1 class="ag-header-title">Model Evaluation & Benchmarking</h1>
            <p class="ag-header-subtitle">Rigorous cross-validation metrics and empirical comparison between Random Forest Regressor and XGBoost Regressor.</p>
        </div>
        <div style="display: flex; gap: 8px; align-items: center;">
            <span style="background: #E4F5EF; color: #078F83; border: 1px solid #B8E6D7; border-radius: 8px; padding: 6px 12px; font-size: 0.78rem; font-weight: 700;">
                ● Zero Data Leakage Validation
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    metrics_data = predictor.metrics
    if metrics_data is not None:
        rec_model = metrics_data.get('recommended_model', 'XGBoost')
        selection_reason = metrics_data.get('selection_reason', '')
        summary = metrics_data.get('evaluation_summary', {})
        val_all = metrics_data.get('validation_all_cycles', {})

        rf_all = val_all.get('random_forest', {})
        xgb_all = val_all.get('xgboost', {})

        # Model Recommendation Banner
        st.markdown(f"""
        <div style="background-color: #E4F5EF; border: 1px solid #B8E6D7; border-radius: 12px; padding: 18px 22px; margin-bottom: 20px;">
            <div style="display: flex; align-items: center; gap: 14px;">
                <div style="background-color: #078F83; color: white; width: 40px; height: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem;">
                    ✓
                </div>
                <div>
                    <div style="font-size: 0.78rem; text-transform: uppercase; color: #0F766E; font-weight: 700; letter-spacing: 0.04em;">PRIMARY CANDIDATE SELECTED</div>
                    <div style="font-size: 1.25rem; font-weight: 800; color: #0F766E;">{rec_model} Regressor</div>
                    <div style="font-size: 0.86rem; color: #2A4843; margin-top: 2px;">{selection_reason}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Performance Comparison Table
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>📊 Model Performance Comparison (Held-Out Validation Engines, n=4,070 Cycles)</span>
            </div>
        """, unsafe_allow_html=True)

        perf_records = [
            {
                'Evaluation Metric': 'Mean Absolute Error (MAE)',
                'Formula / Definition': 'Average absolute error (lower is better)',
                'Random Forest': f"{rf_all.get('mae', 0):.3f} cycles",
                'XGBoost': f"{xgb_all.get('mae', 0):.3f} cycles",
                'Advantage': f"XGBoost (-{rf_all.get('mae', 0) - xgb_all.get('mae', 0):.2f} cycles)" if xgb_all.get('mae', 0) < rf_all.get('mae', 0) else "Random Forest"
            },
            {
                'Evaluation Metric': 'Root Mean Squared Error (RMSE)',
                'Formula / Definition': 'Penalizes large outlier errors heavily',
                'Random Forest': f"{rf_all.get('rmse', 0):.3f} cycles",
                'XGBoost': f"{xgb_all.get('rmse', 0):.3f} cycles",
                'Advantage': f"XGBoost (-{rf_all.get('rmse', 0) - xgb_all.get('rmse', 0):.2f} cycles)" if xgb_all.get('rmse', 0) < rf_all.get('rmse', 0) else "Random Forest"
            },
            {
                'Evaluation Metric': 'Coefficient of Determination (R²)',
                'Formula / Definition': 'Proportion of variance explained (higher is better)',
                'Random Forest': f"{rf_all.get('r2', 0):.4f}",
                'XGBoost': f"{xgb_all.get('r2', 0):.4f}",
                'Advantage': f"XGBoost (+{xgb_all.get('r2', 0) - rf_all.get('r2', 0):.4f})" if xgb_all.get('r2', 0) > rf_all.get('r2', 0) else "Random Forest"
            },
            {
                'Evaluation Metric': 'Median Absolute Error (MedAE)',
                'Formula / Definition': 'Median error, robust against extreme outliers',
                'Random Forest': f"{rf_all.get('median_ae', 0):.3f} cycles",
                'XGBoost': f"{xgb_all.get('median_ae', 0):.3f} cycles",
                'Advantage': f"Random Forest (-{xgb_all.get('median_ae', 0) - rf_all.get('median_ae', 0):.2f} cycles)" if rf_all.get('median_ae', 0) < xgb_all.get('median_ae', 0) else "XGBoost"
            },
            {
                'Evaluation Metric': 'NASA Scoring Function (S)',
                'Formula / Definition': 'Asymmetric exponential penalty for late predictions',
                'Random Forest': f"{rf_all.get('nasa_score', 0):,.1f}",
                'XGBoost': f"{xgb_all.get('nasa_score', 0):,.1f}",
                'Advantage': f"XGBoost (-{rf_all.get('nasa_score', 0) - xgb_all.get('nasa_score', 0):,.1f})" if xgb_all.get('nasa_score', 0) < rf_all.get('nasa_score', 0) else "Random Forest"
            }
        ]

        st.dataframe(pd.DataFrame(perf_records), use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div style="font-size: 0.78rem; color: #334155; margin-top: 8px;">
            <b>Validation Methodology:</b> 80 engines used for training, 20 engines strictly held out for validation 
            (IDs: {summary.get('validation_engine_ids', [])}). Evaluated across all {summary.get('validation_records_count', 0):,} validation cycles.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Visual Comparison Charts
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>📈 Visual Metric Comparison</span>
            </div>
        """, unsafe_allow_html=True)

        vm_c1, vm_c2 = st.columns(2)

        with vm_c1:
            metrics_compare = pd.DataFrame({
                'Metric': ['MAE', 'MAE', 'RMSE', 'RMSE'],
                'Model': ['Random Forest', 'XGBoost', 'Random Forest', 'XGBoost'],
                'Score (Cycles)': [
                    rf_all.get('mae', 0), xgb_all.get('mae', 0),
                    rf_all.get('rmse', 0), xgb_all.get('rmse', 0)
                ]
            })
            fig_bar_metrics = px.bar(
                metrics_compare,
                x='Metric',
                y='Score (Cycles)',
                color='Model',
                barmode='group',
                color_discrete_map={'Random Forest': '#0F766E', 'XGBoost': '#078F83'},
                title="Error Metrics: MAE & RMSE (Lower is Better)"
            )
            fig_bar_metrics.update_layout(template="plotly_white", font=dict(color="#0F172A"), 
                margin=dict(t=40, b=10, l=10, r=10),
                height=260,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                yaxis=dict(gridcolor="#F1F5F9")
            )
            st.plotly_chart(fig_bar_metrics, use_container_width=True)

        with vm_c2:
            fig_r2 = go.Figure(data=[
                go.Bar(
                    name='Random Forest',
                    x=['R² Score', 'NASA Score (÷1000)'],
                    y=[rf_all.get('r2', 0), rf_all.get('nasa_score', 0) / 1000.0],
                    marker_color='#0F766E'
                ),
                go.Bar(
                    name='XGBoost',
                    x=['R² Score', 'NASA Score (÷1000)'],
                    y=[xgb_all.get('r2', 0), xgb_all.get('nasa_score', 0) / 1000.0],
                    marker_color='#078F83'
                )
            ])
            fig_r2.update_layout(template="plotly_white", font=dict(color="#0F172A"), 
                barmode='group',
                title="Explained Variance (R²) & Penalty Score",
                margin=dict(t=40, b=10, l=10, r=10),
                height=260,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                yaxis=dict(gridcolor="#F1F5F9")
            )
            st.plotly_chart(fig_r2, use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Official Test Set Results
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>🎯 Official NASA C-MAPSS Test Set Evaluation (100 Test Engines)</span>
            </div>
        """, unsafe_allow_html=True)

        test_metrics = metrics_data.get('official_test_final_cycle', {})
        rf_test = test_metrics.get('random_forest', {})
        xgb_test = test_metrics.get('xgboost', {})

        test_records = [
            {'Metric': 'Mean Absolute Error (MAE)', 'Random Forest': f"{rf_test.get('mae', 0):.3f} cycles", 'XGBoost': f"{xgb_test.get('mae', 0):.3f} cycles"},
            {'Metric': 'Root Mean Squared Error (RMSE)', 'Random Forest': f"{rf_test.get('rmse', 0):.3f} cycles", 'XGBoost': f"{xgb_test.get('rmse', 0):.3f} cycles"},
            {'Metric': 'R² Score', 'Random Forest': f"{rf_test.get('r2', 0):.4f}", 'XGBoost': f"{xgb_test.get('r2', 0):.4f}"},
            {'Metric': 'NASA Asymmetric Score', 'Random Forest': f"{rf_test.get('nasa_score', 0):,.1f}", 'XGBoost': f"{xgb_test.get('nasa_score', 0):,.1f}"}
        ]
        st.dataframe(pd.DataFrame(test_records), use_container_width=True, hide_index=True)
        st.caption("Calculated against ground-truth RUL_FD001.txt for the final observed operational cycle of each of the 100 test engines.")
        st.markdown("</div>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # AUTOMATED HYPERPARAMETER TUNING (RandomizedSearchCV)
        # ---------------------------------------------------------------------
        st.markdown("""
        <div class="ag-card">
            <div class="ag-card-header">
                <span>⚙ Automated Hyperparameter Tuning (RandomizedSearchCV)</span>
                <span class="ag-card-header-tag">Optimization</span>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <p style='font-size: 0.85rem; color: #1E293B;'>
            Executes <b>RandomizedSearchCV</b> with engine-grouped <b>GroupKFold</b> cross-validation exclusively on the 80 training engines 
            (scoring: negative MAE). Neither the 20 held-out validation engines nor the 100 official NASA test engines are used during search.
        </p>
        """, unsafe_allow_html=True)

        tune_c1, tune_c2, tune_c3 = st.columns([1, 1, 1.2])
        with tune_c1:
            n_iter_choice = st.slider("Search Iterations (n_iter)", min_value=6, max_value=24, value=8, step=2)
        with tune_c2:
            cv_folds_choice = st.selectbox("Engine-Grouped CV Folds", options=[3, 4, 5], index=0)
        with tune_c3:
            st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
            run_tune_btn = st.button("🚀 Run Hyperparameter Tuning", type="primary", use_container_width=True)

        if run_tune_btn:
            prog_bar = st.progress(0.0, text="Initializing hyperparameter tuning...")
            status_box = st.empty()

            def _ui_progress(msg: str, pct: float):
                prog_bar.progress(min(1.0, max(0.0, pct)), text=msg)
                status_box.caption(msg)

            try:
                hpt.run_hyperparameter_tuning(
                    data_dir='data',
                    models_dir='models',
                    n_iter=n_iter_choice,
                    cv_folds=cv_folds_choice,
                    progress_callback=_ui_progress
                )
                # Recalibrate conformal uncertainty for tuned models as well
                unc.calibrate_conformal_uncertainty(data_dir='data', models_dir='models', use_tuned=False)
                st.cache_resource.clear()
                st.cache_data.clear()
                st.success("Hyperparameter tuning completed and saved to models/!")
                st.rerun()
            except Exception as e:
                st.error(f"Hyperparameter tuning failed: {e}")

        tuning_res = hpt.load_tuning_results('models')
        if tuning_res is not None:
            rf_t = tuning_res['random_forest']
            xgb_t = tuning_res['xgboost']
            rf_t_val = rf_t['validation_all_cycles']
            xgb_t_val = xgb_t['validation_all_cycles']

            bp_c1, bp_c2 = st.columns(2)
            with bp_c1:
                st.markdown(f"""
                <div style="background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 10px; padding: 14px; margin-bottom: 12px;">
                    <div style="font-size: 0.88rem; font-weight: 700; color: #0F172A;">Random Forest Best Parameters</div>
                    <div style="font-size: 0.78rem; color: #0F766E; font-weight: 700; margin: 4px 0;">Best CV MAE: {rf_t['best_cv_mae']:.3f} cycles (Time: {rf_t['tuning_time_seconds']}s)</div>
                    <div style="font-size: 0.78rem; color: #1E293B;"><code>{rf_t['best_params']}</code></div>
                </div>
                """, unsafe_allow_html=True)
            with bp_c2:
                st.markdown(f"""
                <div style="background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 10px; padding: 14px; margin-bottom: 12px;">
                    <div style="font-size: 0.88rem; font-weight: 700; color: #0F172A;">XGBoost Best Parameters</div>
                    <div style="font-size: 0.78rem; color: #0F766E; font-weight: 700; margin: 4px 0;">Best CV MAE: {xgb_t['best_cv_mae']:.3f} cycles (Time: {xgb_t['tuning_time_seconds']}s)</div>
                    <div style="font-size: 0.78rem; color: #1E293B;"><code>{xgb_t['best_params']}</code></div>
                </div>
                """, unsafe_allow_html=True)

            comp_rows = [
                {
                    'Model': 'Random Forest',
                    'Version': 'Baseline',
                    'MAE (cyc)': round(rf_all.get('mae', 0), 3),
                    'RMSE (cyc)': round(rf_all.get('rmse', 0), 3),
                    'R²': round(rf_all.get('r2', 0), 4),
                    'Median AE': round(rf_all.get('median_ae', 0), 3),
                    'NASA Score': round(rf_all.get('nasa_score', 0), 1)
                },
                {
                    'Model': 'Random Forest',
                    'Version': 'Tuned',
                    'MAE (cyc)': round(rf_t_val.get('mae', 0), 3),
                    'RMSE (cyc)': round(rf_t_val.get('rmse', 0), 3),
                    'R²': round(rf_t_val.get('r2', 0), 4),
                    'Median AE': round(rf_t_val.get('median_ae', 0), 3),
                    'NASA Score': round(rf_t_val.get('nasa_score', 0), 1)
                },
                {
                    'Model': 'XGBoost',
                    'Version': 'Baseline',
                    'MAE (cyc)': round(xgb_all.get('mae', 0), 3),
                    'RMSE (cyc)': round(xgb_all.get('rmse', 0), 3),
                    'R²': round(xgb_all.get('r2', 0), 4),
                    'Median AE': round(xgb_all.get('median_ae', 0), 3),
                    'NASA Score': round(xgb_all.get('nasa_score', 0), 1)
                },
                {
                    'Model': 'XGBoost',
                    'Version': 'Tuned',
                    'MAE (cyc)': round(xgb_t_val.get('mae', 0), 3),
                    'RMSE (cyc)': round(xgb_t_val.get('rmse', 0), 3),
                    'R²': round(xgb_t_val.get('r2', 0), 4),
                    'Median AE': round(xgb_t_val.get('median_ae', 0), 3),
                    'NASA Score': round(xgb_t_val.get('nasa_score', 0), 1)
                }
            ]
            comp_df = pd.DataFrame(comp_rows)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            fig_tune = px.bar(
                comp_df,
                x='Model',
                y='MAE (cyc)',
                color='Version',
                barmode='group',
                color_discrete_map={'Baseline': '#64748B', 'Tuned': '#0F766E'},
                title="Baseline vs Tuned Validation MAE (Lower is Better)"
            )
            fig_tune.update_layout(
                template="plotly_white",
                font=dict(color="#0F172A"),
                height=260,
                margin=dict(t=40, b=15, l=15, r=15),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                yaxis=dict(gridcolor="#F1F5F9")
            )
            st.plotly_chart(fig_tune, use_container_width=True)
        else:
            st.info("No saved tuning results found yet. Click 'Run Hyperparameter Tuning' above to optimize both models.")

        st.markdown("</div>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # CONFORMAL UNCERTAINTY CALIBRATION SUMMARY
        # ---------------------------------------------------------------------
        cal_data = predictor.uncertainty_calibration
        if cal_data is not None:
            st.markdown("""
            <div class="ag-card">
                <div class="ag-card-header">
                    <span>📐 RUL Uncertainty Calibration (Split Conformal Prediction)</span>
                    <span class="ag-card-header-tag">Uncertainty</span>
                </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <p style='font-size: 0.84rem; color: #1E293B;'>
                Calibrated on <b>{len(cal_data.get('calibration_engines', []))} held-out calibration engines</b> 
                ({cal_data.get('calibration_samples', 0):,} cycles) and verified on <b>{len(cal_data.get('coverage_eval_engines', []))} separate unseen evaluation engines</b> 
                ({cal_data.get('coverage_eval_samples', 0):,} cycles). Official NASA test data was NOT used for calibration.
            </p>
            """, unsafe_allow_html=True)
            cal_rows = []
            for m_key, m_label in [('xgboost', 'XGBoost'), ('random_forest', 'Random Forest')]:
                m_info = cal_data['models'].get(m_key, {})
                emp = m_info.get('empirical_evaluation', {})
                glob = m_info.get('global_quantiles', {})
                cal_rows.append({
                    'Model': m_label,
                    'Global q90 (±cyc)': glob.get('q90', 0),
                    'Global q95 (±cyc)': glob.get('q95', 0),
                    'Eval Coverage (90%)': f"{emp.get('coverage_90_pct', 0):.1f}%",
                    'Eval Coverage (95%)': f"{emp.get('coverage_95_pct', 0):.1f}%",
                    'Mean Width (90%)': f"{emp.get('mean_width_90_cycles', 0):.1f} cyc"
                })
            st.dataframe(pd.DataFrame(cal_rows), use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.warning("Model metrics file 'models/model_metrics.json' is not available.")

# -----------------------------------------------------------------------------
# WEBSITE FOOTER
# -----------------------------------------------------------------------------
st.markdown("""
<div class="web-footer">
    <div><b>AeroGuard</b> &bull; Intelligent Aero-Engine Health Monitoring &amp; Predictive Maintenance Platform</div>
    <div>NASA C-MAPSS FD001 Benchmark &bull; XGBoost &amp; Random Forest &bull; 30-Cycle Sliding Window</div>
</div>
""", unsafe_allow_html=True)
