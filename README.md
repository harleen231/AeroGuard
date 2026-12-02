# AeroGuard – Intelligent Aero-Engine Health Monitoring and Predictive Maintenance System

AeroGuard is a predictive maintenance and condition monitoring web application designed for aircraft turbofan engines. Built upon the **NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)** dataset, AeroGuard leverages machine learning to analyze multi-channel sensor degradation trajectories, calculate Remaining Useful Life (RUL), detect early sensor anomalies, and prioritize fleet maintenance actions.

---

## 1. System Architecture & Project Structure

The project maintains a clean, understandable, and modular structure:

```text
AeroGuard/
│
├── data/
│   ├── train_FD001.txt                  # Run-to-failure training data (100 engines)
│   ├── test_FD001.txt                   # Operational trajectories (100 test engines)
│   ├── RUL_FD001.txt                    # Ground truth RUL for test engines
│   ├── sample_engine_30_cycles.csv      # Ready-to-use 30-cycle template for simulator
│   └── README.md                        # Dataset documentation & column schema
│
├── models/
│   ├── random_forest.pkl                # Baseline Scikit-learn RandomForestRegressor
│   ├── xgboost.pkl                      # Baseline XGBoost Regressor
│   ├── random_forest_tuned.pkl          # Tuned Random Forest (RandomizedSearchCV)
│   ├── xgboost_tuned.pkl                # Tuned XGBoost (RandomizedSearchCV)
│   ├── model_metrics.json               # Baseline validation & official test metrics
│   ├── tuning_results.json              # Hyperparameter search & baseline-vs-tuned metrics
│   ├── uncertainty_calibration.json     # Split Conformal Prediction quantiles & coverage
│   ├── shap_global_summary.json         # Precomputed global SHAP importance summary
│   └── feature_config.json              # Canonical 87-feature schema & baseline statistics
│
├── app.py                               # Complete Streamlit UI & interactive dashboards
├── preprocessing.py                     # Data loading, RUL capping, & 87-feature engineering
├── train.py                             # Engine-grouped baseline training & evaluation
├── hyperparameter_tuning.py             # Automated RandomizedSearchCV with GroupKFold
├── explainability.py                    # SHAP global & local Explainable AI module
├── uncertainty.py                       # Split Conformal Prediction RUL intervals
├── prediction.py                        # Real-time inference, intervals, & deviation analysis
├── requirements.txt                     # Python package dependencies
└── README.md                            # Comprehensive project documentation
```

---

## 2. Machine Learning Methodology

### 30-Cycle Sliding Window Feature Engineering (87 Features)
Turbofan engine degradation exhibits non-linear temporal dynamics. Rather than relying on static single-cycle snapshots, AeroGuard constructs an **87-feature multivariate representation** over a 30-operational-cycle sliding window:

For each of the **21 sensor measurements**:
1. **Rolling Mean (21 features)**: Smooths sensor noise and captures underlying baseline drift.
2. **Rolling Standard Deviation (21 features)**: Measures operational variance and combustion stability.
3. **Latest Value (21 features)**: Captures current cycle operational state.
4. **Rate of Change (21 features)**: Quantifies degradation rate $(\Delta\text{Sensor} / \Delta\text{Cycle})$ across the 30-cycle window.

Plus:
- **Operational Settings (3 features)**: `setting_1`, `setting_2`, and `setting_3`.

**Integrity Safeguards:**
- Observations are strictly ordered chronologically.
- Feature windows are strictly isolated per engine (no cross-engine contamination).
- Never uses future sensor readings (zero lookahead bias).
- The exact same transformation pipeline is applied during training and real-time inference.

### Piecewise Linear RUL Target & Capping
In the early life of an aircraft engine, health remains nominal and degradation is negligible. Following aviation maintenance literature, training RUL is capped at **125 cycles**:
$$\text{RUL}_{\text{target}} = \min(\text{Max Cycle} - \text{Current Cycle}, 125)$$

### Explainable AI – SHAP (`explainability.py`)
AeroGuard uses **SHapley Additive exPlanations (`shap.TreeExplainer`)** for both Random Forest and XGBoost on the exact 87 engineered features:
- **Global Feature Importance Bar Chart**: Ranks features by mean absolute SHAP value across held-out validation samples (in cycles of RUL impact).
- **SHAP Summary Beeswarm Plot**: Displays both the direction of impact (x-axis: right of 0 increases RUL, left of 0 decreases RUL) and feature value magnitude (color: blue = low, red = high).
- **Local Waterfall Explanation**: Decomposes an individual engine's predicted RUL starting from the baseline expected value, showing how the top 10 features push the prediction higher or lower.

### Automated Hyperparameter Tuning (`hyperparameter_tuning.py`)
- Uses `RandomizedSearchCV` with `GroupKFold` cross-validation grouped by `engine_id` exclusively on the **80 training engines** (scoring: `neg_mean_absolute_error`, `random_state=42`).
- Neither the 20 held-out validation engines nor the 100 official NASA test engines are ever used during hyperparameter search.
- **Random Forest Search Space**: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`.
- **XGBoost Search Space**: `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda`.
- Tuned models are saved to `models/random_forest_tuned.pkl` and `models/xgboost_tuned.pkl`, and compared against baselines in `models/tuning_results.json`.

### RUL Uncertainty Estimation (`uncertainty.py`)
- Uses **Split Conformal Prediction** (regime-aware across Low `[0, 30]`, Mid `(30, 75]`, and High `(75, 125]` predicted RUL) to produce **90%** and **95%** prediction intervals around point RUL estimates.
- **Zero-Leakage Calibration Split**: The 20 held-out validation engines (unseen during training) are split by `engine_id` into **10 calibration engines** (for finite-sample conformal residual quantiles) and **10 evaluation engines** (for out-of-sample empirical coverage verification). The official NASA test set is never used for calibration.
- All outputs are bounded within `[0, 125]` cycles with `lower_bound <= predicted_rul <= upper_bound`.
- **Interpretation**: Prediction intervals reflect statistical uncertainty in the RUL estimate based on calibration residuals—**not** a probability or guarantee of actual engine failure time. Narrow intervals indicate relatively lower estimation uncertainty; wide intervals indicate higher estimation uncertainty.

### Actual NASA Data vs. Simulated Inputs
- **Actual NASA C-MAPSS FD001 Data**: Used for all model training, hyperparameter tuning, SHAP global/local analysis, conformal uncertainty calibration, Fleet Monitoring, Engine Diagnostics, Maintenance Center, and Mode 2/Mode 3 of the Prediction Simulator.
- **Simulated Inputs**: Only **Mode 1 (Manual Parameter Entry)** in the Prediction Simulator synthesizes a 30-cycle window around user-adjusted sensor values using empirical operating templates.

---

## 3. Evaluation Metrics & Experimental Results

Models are trained on **80 engines** and evaluated on **20 held-out validation engines** (4,070 total operational cycles), strictly preventing row-level data leakage.

### Real Empirical Validation Results (20 Held-Out Engines, 4,070 Cycles)

| Evaluation Metric | Random Forest Regressor | XGBoost Regressor | Winning Model |
| :--- | :---: | :---: | :---: |
| **MAE (Mean Absolute Error)** | 11.57 cycles | **10.71 cycles** | **XGBoost (-0.86 cycles)** |
| **RMSE (Root Mean Squared Error)** | 16.60 cycles | **14.78 cycles** | **XGBoost (-1.82 cycles)** |
| **$R^2$ Score (Explained Variance)** | 0.8417 | **0.8745** | **XGBoost (+0.0328)** |
| **Median Absolute Error (MedAE)** | **7.39 cycles** | 7.41 cycles | Random Forest |
| **NASA Asymmetric Scoring Function** | 30,669.5 | **18,808.5** | **XGBoost (-38.7% penalty)** |
| **Training Duration** | 8.05 seconds | **0.53 seconds** | **XGBoost (15x faster)** |

*Based on empirical validation superiority across MAE, RMSE, $R^2$, and the critical NASA asymmetric penalty score, **XGBoost Regressor is configured as the primary production engine**.*

### Metric Definitions
1. **MAE**: Average magnitude of cycle prediction error. Lower is better.
2. **RMSE**: Penalizes large prediction errors quadratically. Lower is better.
3. **$R^2$ Score**: Proportion of RUL variance explained by model features. Higher is better.
4. **Median Absolute Error**: Median error robust against extreme anomalies. Lower is better.
5. **NASA Scoring Function**:
   $$d_i = \hat{y}_i - y_i$$
   $$s_i = \begin{cases} \exp(-d_i / 13) - 1 & \text{if } d_i < 0 \text{ (early prediction)} \\ \exp(d_i / 10) - 1 & \text{if } d_i \ge 0 \text{ (late prediction)} \end{cases}$$
   $$\text{Total Score} = \sum_{i=1}^N s_i$$
   *Penalizes late predictions (overestimating remaining engine life) more severely than early predictions, matching aircraft airworthiness risk.*

---

## 4. Application Modules (Five Main Workspaces)

1. **Prediction Simulator (Default Landing Page)**:
   - **Mode 1: Interactive Parameter Entry (Manual Input):** Direct entry of all 24 operational variables (3 flight settings, cycle, and 21 turbofan sensor channels). Features physical descriptions, units, and healthy reference range indicators organized into subsystem tabs (Flight Settings, Temperatures, Pressures, Rotor Speeds, Fuel & Bleed).
   - **One-Click Degradation Presets:** Instantly load representative operating profiles: Healthy State (RUL >110), Attention State (RUL ~55), Warning State (RUL ~16), Critical State (RUL ~4), or load parameters directly from any fleet engine.
   - **Mode 2: Select Existing Fleet Engine:** Loads the real 30-cycle operational service history from active or historical fleet engines.
   - **Mode 3: Upload 30-Cycle CSV Telemetry File:** Upload custom telemetry files or download the provided CSV template.
   - **Real-Time Visual Gauge & Assessment:** Semicircular Plotly RUL gauge with color-coded health zones (Critical, Warning, Attention, Healthy), status pill, and maintenance action directive.
   - **Head-to-Head Model Comparison:** Evaluates both XGBoost and Random Forest on the identical 87-feature vector to show prediction consensus and delta.
   - **Sensor Deviation Telemetry:** Horizontal Z-score visualizer identifying which specific parameters are drifting beyond nominal bounds.
2. **Fleet Monitoring**:
   - High-level executive dashboard showing total monitored engines, average fleet RUL, and risk breakdown.
   - Interactive Plotly health donut chart and RUL distribution histogram.
   - Interactive bar chart displaying predicted RUL for every fleet engine.
   - Searchable and filterable Fleet Risk Registry sorted by lowest RUL first.
3. **Engine Diagnostics**:
   - Single-engine diagnostic workspace with cycle history telemetry.
   - Interactive sensor channel selector with healthy reference band (5th–95th percentile).
   - Multi-channel relative drift comparison showcasing HPC/LPT degradation signatures.
4. **Maintenance Center**:
   - Prioritized maintenance queue converting predictions into prescriptive work orders.
   - Clear maintenance directives: Critical (immediate grounding/assessment), Warning (borescopic inspection), Attention (scheduled turnaround), Healthy (routine monitoring).
   - Search, status filtering, and one-click CSV report export.
5. **Model Performance**:
   - Direct empirical comparison table of Random Forest vs XGBoost across MAE, RMSE, $R^2$, MedAE, and NASA score.
   - Error comparison bar charts and official NASA C-MAPSS test set evaluation (100 test engines).

---

## 5. Installation and Execution

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train Baseline Models
```bash
python train.py
```
*Note: Model training is executed as a separate step. Models and metrics are saved to `models/` and are not retrained every time the application starts.*

### Step 3: Run Hyperparameter Tuning & Uncertainty Calibration (Optional CLI)
```bash
python hyperparameter_tuning.py
python uncertainty.py
```
*You can also trigger hyperparameter tuning interactively from the **Model Performance** page inside the Streamlit dashboard.*

### Step 4: Launch the AeroGuard Web Application
```bash
streamlit run app.py
```
Open your browser to the local URL (typically `http://localhost:8501`).

---

## 6. Limitations
- **Single Operating Regime (FD001)**: Models are trained on sea-level, single-fault-mode C-MAPSS FD001 data and do not generalize directly to multi-altitude/multi-fault datasets (`FD002`–`FD004`) without regime normalization.
- **Finite Calibration Sample**: Split conformal calibration uses 10 held-out engines (with 10 separate engines for coverage verification), so empirical coverage can vary slightly across unseen engine cohorts.
- **TreeExplainer Runtime**: Computing global SHAP values for deep Random Forest ensembles on CPU is slower than XGBoost; results are cached in Streamlit (`max_samples=100`) and summarized in `models/shap_global_summary.json`.

---

## 6. Dataset Download Options

AeroGuard supports both:
- **Local Files**: Placing `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` inside `data/`.
- **KaggleHub Automatic Download**: Automatically retrieves the NASA C-MAPSS dataset from Kaggle via `kagglehub.dataset_download("behrad3d/nasa-cmaps")`.

---

## 7. Educational Prototype Disclaimer

> **Disclaimer:** AeroGuard is an educational and analytical prototype developed using NASA C-MAPSS simulated turbofan engine data. Predictions and maintenance prioritization outputs are not certified aircraft maintenance recommendations and must never replace official OEM aircraft maintenance manuals, airworthiness directives, or certified aviation maintenance technician sign-offs.
