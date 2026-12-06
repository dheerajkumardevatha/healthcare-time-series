# Healthcare Operations Time Series Forecasting

Time series forecasting for hospital operations — surgery duration prediction, patient flow forecasting, and capacity planning.

Built on the same approach used at Core Mobile Inc for surgery time and patient discharge prediction under HIPAA/FISMA compliance. **Synthetic data only — no real patient records.**

---

## Quick Start

```bash
git clone https://github.com/dheerajdevatha/healthcare-time-series
cd healthcare-time-series
pip install -r requirements.txt
python demo.py
```

> **Note on Prophet**: on some systems you may need `pip install prophet` separately before `pip install -r requirements.txt`. Prophet depends on PyStan and can require a C++ compiler. If the install fails, see [Prophet installation docs](https://facebook.github.io/prophet/docs/installation.html).

The demo runs end-to-end in under 5 minutes and writes three charts to `outputs/`.

---

## What This Models

| Problem | Approach | Target Metric |
|---|---|---|
| Daily surgery volume | SARIMA (1,1,1)(1,1,0,7) + Prophet | MAE ~2.5 surgeries/day |
| Surgery duration | XGBoost + bootstrap PI | MAE ~15 min |
| Discharge count | XGBoost with lag features | MAE ~2 patients/day |
| Overrun risk | Feature importance + heatmap | Ranked risk table |

### Realistic Model Benchmarks

```
Model                        MAE     RMSE    MAPE    Coverage (95% PI)
─────────────────────────────────────────────────────────────────────
SARIMA (surgery volume)      2.4     3.1     10.2%   0.936
Prophet (surgery volume)     2.7     3.5     11.5%   0.961
XGBoost (duration, min)     14.8    19.3     12.8%   0.944
```

MAE of ~15 min for surgery duration is consistent with published OR scheduling literature. The main sources of irreducible error are unexpected intraoperative findings, patient-specific physiological response, and surgeon-day variability — none of which are observable in pre-operative features.

---

## Why Time Series in Healthcare is Hard

**Irregular seasonality**: Hospital demand has daily, weekly, and annual cycles that interact. Flu season compresses the weekly pattern; summer holidays flatten elective volume. Standard ARIMA assumes stationarity; real OR schedules don't.

**Surgeon variability**: Two surgeons performing the same procedure can differ by 40+ minutes. This is systematic (learnable) but surgeon-specific historical data is sparse for new staff.

**Emergency demand shocks**: An unexpected trauma case or surgical complication displaces the entire day's elective schedule. No predictive model can anticipate individual emergencies — the model's job is to quantify risk so schedulers build in slack.

**Prediction intervals matter more than point forecasts**: An OR manager doesn't need "24.3 surgeries on Thursday" — they need "20–29 surgeries with 95% confidence" to decide whether to hold a backup room. This project models intervals explicitly.

---

## Project Structure

```
healthcare-time-series/
├── demo.py                       ← end-to-end pipeline, run this first
├── requirements.txt
├── data/
│   └── generate_data.py          ← synthetic data generator (3 tables)
├── src/
│   ├── feature_engineering.py    ← temporal + operational features
│   ├── forecaster.py             ← SARIMA, Prophet, XGBoost
│   ├── evaluator.py              ← MAE, RMSE, MAPE, coverage, plots
│   └── insights.py               ← operational recommendations
├── notebooks/
│   ├── 01_eda_hospital_operations.ipynb
│   ├── 02_surgery_time_forecast.ipynb
│   └── 03_discharge_prediction.ipynb
├── tests/
│   └── test_forecaster.py        ← pytest suite (~40 tests)
└── outputs/                      ← charts saved here (gitignored)
```

---

## Data Model

Three synthetic tables — no real patient data:

**`surgeries`** (15,000 records): `surgery_id`, `surgery_date`, `surgeon_id` (S001–S020), `specialty`, `scheduled_duration_min`, `actual_duration_min`, `start_hour`, `case_complexity`, `patient_age_group`, `overrun_flag`

**`daily_operations`** (730 days): `total_surgeries`, `overrun_rate`, `bed_occupancy_rate`, `discharge_count`, `staff_on_duty`, `emergency_cases`

**`patient_flow`** (17,520 hourly rows): `date`, `hour`, `admissions`, `discharges`, `current_census`, `icu_occupancy`, `ed_arrivals`

Realistic statistical patterns built in:
- Monday backlog from weekend: +4 surgeries above weekday average
- Flu season (Dec–Feb): bed occupancy jumps from 0.72 to 0.87
- Surgeon S003/S015 have systematic overrun bias; S007 runs efficient
- Orthopaedic volume peaks in winter; urological in summer

---

## Feature Engineering Highlights

**Cyclical encoding**: Day-of-week and hour-of-day use sin/cos transforms (`dow_sin`, `dow_cos`, `hour_sin`, `hour_cos`) so Monday and Sunday are adjacent in feature space — an ordinal integer encoding creates a false distance between them.

**Surgeon historical overrun rate**: Computed on the full dataset as a leave-one-out estimate in production. Here computed globally for simplicity; in deployment this would be a rolling 90-day window per surgeon.

**Lag features**: `last_7_days_avg_overrun` and `discharge_lag7` capture the autocorrelation structure directly, reducing the need for complex ARIMA components in the ML models.

**Bootstrap prediction intervals**: XGBoost produces point predictions. Prediction intervals come from bootstrap resampling of in-sample residuals, which correctly captures heteroskedastic error (longer surgeries have wider intervals than short ones).

---

## Notebooks

| Notebook | Contents |
|---|---|
| `01_eda_hospital_operations.ipynb` | Volume patterns, specialty/complexity heatmaps, surgeon comparison, seasonal decomposition |
| `02_surgery_time_forecast.ipynb` | SARIMA diagnostics, Prophet components, 90-day test comparison, 30-day forward forecast |
| `03_discharge_prediction.ipynb` | Feature importance, prediction intervals, bed occupancy risk calendar, bottleneck recommendations |

Run notebooks with: `jupyter notebook notebooks/`

---

## Tests

```bash
pytest tests/ -v
```

~40 tests covering data generation, feature engineering, all three model classes, evaluator metrics, and insight generators.

---

## Real-World Context

At **Core Mobile Inc**, similar models were built for:
- **Surgery Time Prediction**: XGBoost and gradient boosting on pre-operative features (procedure code, surgeon, patient demographics, historical OR utilisation). Deployed under HIPAA Business Associate Agreement with de-identified feature pipelines.
- **Patient Discharge Prediction**: Time-series model on census + discharge lag features to predict daily discharge volume, feeding into bed management workflows.
- **Compliance**: All models operated on de-identified data with audit logging per FISMA controls. No PII in model inputs or outputs.

This repository demonstrates the same modelling patterns on fully synthetic data for portfolio purposes.

---

## Stack

| Library | Purpose |
|---|---|
| `statsmodels` | SARIMA via SARIMAX |
| `prophet` | Trend + seasonality decomposition |
| `xgboost` | Duration and discharge regression |
| `scikit-learn` | Train/test splitting, preprocessing |
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` / `seaborn` | Visualisation |
| `scipy` | Bootstrap statistics |
| `pytest` | Test suite |
