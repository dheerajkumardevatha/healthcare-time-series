"""
demo.py — End-to-end healthcare time series forecasting pipeline.

Runs fully locally. No external data required.

Steps:
  1. Generate synthetic hospital operations data
  2. Feature engineering
  3. Fit SARIMA on daily surgery volume (last 90 days as test)
  4. Fit Prophet on same series
  5. Fit GradientBoosting surgery duration predictor
  6. Print model comparison table
  7. Print operational insights
  8. Save 3 charts to outputs/
"""

import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Project modules ────────────────────────────────────────────────────────
from data.generate_data import generate_surgeries, generate_daily_operations, generate_patient_flow
from src.feature_engineering import HospitalFeatureEngineer
from src.forecaster import SARIMAForecaster, ProphetForecaster, SurgeryDurationPredictor
from src.evaluator import ForecastEvaluator
from src.insights import OperationalInsights

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DIVIDER = "─" * 65


def banner(text: str):
    print(f"\n{DIVIDER}")
    print(f"  {text}")
    print(DIVIDER)


# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — Generate synthetic data
# ══════════════════════════════════════════════════════════════════════════
banner("STEP 1 · Generating synthetic hospital operations data")

surgeries_df = generate_surgeries(n_records=15_000)
daily_ops_df = generate_daily_operations()
patient_flow_df = generate_patient_flow()

print(f"  Generated {len(surgeries_df):,} surgery records")
print(f"  Generated {len(daily_ops_df):,} days of operations data")
print(f"  Generated {len(patient_flow_df):,} hourly patient flow records")
print(f"  Date range: {daily_ops_df['date'].min()} → {daily_ops_df['date'].max()}")
print(f"  Specialties: {sorted(surgeries_df['specialty'].unique())}")
print(f"  Surgeons: {surgeries_df['surgeon_id'].nunique()} (S001–S020)")


# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — Feature engineering
# ══════════════════════════════════════════════════════════════════════════
banner("STEP 2 · Feature engineering")

fe = HospitalFeatureEngineer()

surgeries_feat = fe.build_surgery_features(surgeries_df)
daily_ops_feat = fe.build_discharge_features(daily_ops_df)

surgery_feature_cols = fe.get_feature_names_surgery()
# Restrict to columns that exist after feature engineering
surgery_feature_cols = [c for c in surgery_feature_cols if c in surgeries_feat.columns]

print(f"  Surgery features built:  {len(surgery_feature_cols)} columns")
print(f"  Discharge features built: {len(fe.get_feature_names_discharge())} columns")

# Sample feature overview
print("\n  Sample surgery feature columns:")
for col in surgery_feature_cols[:8]:
    print(f"    {col}")
print(f"    ... (+{len(surgery_feature_cols) - 8} more)")


# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — SARIMA on daily surgery volume
# ══════════════════════════════════════════════════════════════════════════
banner("STEP 3 · SARIMA — daily surgery volume forecast")

daily_ops_df["date"] = pd.to_datetime(daily_ops_df["date"])
ts = daily_ops_df.set_index("date")["total_surgeries"].asfreq("D")

# 90-day test window
train_ts = ts[:-90]
test_ts = ts[-90:]

sarima = SARIMAForecaster()
t0 = time.time()
sarima.fit(train_ts, order=(1, 1, 1), seasonal_order=(1, 1, 0, 7))
sarima_train_time = time.time() - t0

sarima_pred_df = sarima.predict(steps=90)
sarima_forecast = sarima_pred_df["forecast"].values
sarima_lower = sarima_pred_df["lower_95"].values
sarima_upper = sarima_pred_df["upper_95"].values

diag = sarima.get_diagnostics()
print(f"  AIC: {diag['AIC']}  |  BIC: {diag['BIC']}  |  Ljung-Box p: {diag['ljung_box_pvalue']}")
print(f"  Training time: {sarima_train_time:.1f}s")


# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — Prophet on daily surgery volume
# ══════════════════════════════════════════════════════════════════════════
banner("STEP 4 · Prophet — daily surgery volume forecast")

# Build Prophet input from train set
prophet_train = train_ts.reset_index().rename(columns={"date": "ds", "total_surgeries": "y"})

prophet = ProphetForecaster()
t0 = time.time()
prophet.fit(prophet_train)
prophet_train_time = time.time() - t0

# Predict over training + 90 test days
future_df = prophet.model.make_future_dataframe(periods=90)
prophet_forecast_full = prophet.predict(future_df=future_df)

# Align to test window
prophet_test_rows = prophet_forecast_full.tail(90)
prophet_forecast = prophet_test_rows["yhat"].values
prophet_lower = prophet_test_rows["yhat_lower"].values
prophet_upper = prophet_test_rows["yhat_upper"].values

print(f"  Training time: {prophet_train_time:.1f}s")
print(f"  Trend change points detected: {len(prophet.model.changepoints)}")


# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — GradientBoosting surgery duration predictor
# ══════════════════════════════════════════════════════════════════════════
banner("STEP 5 · GradientBoosting — surgery duration prediction")

# Drop rows with NaNs in feature columns
model_df = surgeries_feat[surgery_feature_cols + ["actual_duration_min"]].dropna()
X = model_df[surgery_feature_cols]
y = model_df["actual_duration_min"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, shuffle=True
)

xgb_model = SurgeryDurationPredictor(n_bootstrap=200)
t0 = time.time()
xgb_model.fit(X_train, y_train)
xgb_train_time = time.time() - t0

xgb_preds = xgb_model.predict(X_test)
xgb_pi = xgb_model.get_prediction_interval(X_test, confidence=0.95)
xgb_lower = xgb_pi["lower_bound"].values
xgb_upper = xgb_pi["upper_bound"].values

print(f"  Training samples: {len(X_train):,}  |  Test samples: {len(X_test):,}")
print(f"  Training time: {xgb_train_time:.1f}s")

# Top 5 features
importance_df = xgb_model.get_feature_importance(surgery_feature_cols)
print("\n  Top 5 predictive features (surgery duration):")
for _, row in importance_df.head(5).iterrows():
    bar = "█" * int(row["importance"] * 200)
    print(f"    {row['feature']:<40} {bar}  ({row['importance']:.4f})")


# ══════════════════════════════════════════════════════════════════════════
# STEP 6 — Model comparison table
# ══════════════════════════════════════════════════════════════════════════
banner("STEP 6 · Model comparison")

evaluator = ForecastEvaluator()

actual_test_ts = test_ts.values

results = {
    "SARIMA (surgery volume)": {
        "actual": actual_test_ts,
        "predicted": sarima_forecast,
        "lower": sarima_lower,
        "upper": sarima_upper,
        "training_time_s": sarima_train_time,
    },
    "Prophet (surgery volume)": {
        "actual": actual_test_ts,
        "predicted": prophet_forecast,
        "lower": prophet_lower,
        "upper": prophet_upper,
        "training_time_s": prophet_train_time,
    },
    "GradientBoosting (duration, min)": {
        "actual": y_test.values,
        "predicted": xgb_preds,
        "lower": xgb_lower,
        "upper": xgb_upper,
        "training_time_s": xgb_train_time,
    },
}

comparison = evaluator.compare_models(results)
print()
print(comparison.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════
# STEP 7 — Operational insights
# ══════════════════════════════════════════════════════════════════════════
banner("STEP 7 · Operational insights")

insights = OperationalInsights()

# Overrun risk factors
print("\n  Top overrun risk combinations (specialty × complexity × time-of-day):")
risk_df = insights.overrun_risk_factors(surgeries_feat)
print(risk_df.head(8).to_string(index=False))

# Capacity forecast summary
# Build a simple forecast df from SARIMA 30-day ahead
future_sarima = sarima.predict(steps=30)
future_sarima.index = pd.date_range(
    start=ts.index[-1] + pd.Timedelta(days=1), periods=30, freq="D"
)
future_sarima = future_sarima.rename(columns={"forecast": "forecast"})

print("\n  Capacity forecast (next 30 days):")
summary_text = insights.capacity_forecast_summary(future_sarima)
for line in summary_text.split("\n"):
    print(f"  {line}")

# Discharge bottleneck
print("\n  Discharge bottleneck analysis:")
bottleneck = insights.discharge_bottleneck_analysis(patient_flow_df)
print(f"    Peak discharge hours: {bottleneck['peak_discharge_hours']}")
for rec in bottleneck["recommendations"][:3]:
    print(f"    → {rec}")


# ══════════════════════════════════════════════════════════════════════════
# STEP 8 — Save charts
# ══════════════════════════════════════════════════════════════════════════
banner("STEP 8 · Saving charts to outputs/")

# Chart 1 — Forecast comparison (SARIMA vs Prophet, 90-day test window)
test_index = test_ts.index
forecast_comparison_df = pd.DataFrame(
    {
        "SARIMA": sarima_forecast,
        "SARIMA_lower": sarima_lower,
        "SARIMA_upper": sarima_upper,
        "Prophet": prophet_forecast,
        "Prophet_lower": prophet_lower,
        "Prophet_upper": prophet_upper,
    },
    index=test_index,
)

fig1 = evaluator.plot_forecast_vs_actual(
    actual=test_ts,
    forecast_df=forecast_comparison_df,
    title="Daily Surgery Volume — SARIMA vs Prophet (90-day test window)",
)
chart1_path = OUTPUT_DIR / "01_forecast_comparison.png"
fig1.savefig(chart1_path, dpi=150, bbox_inches="tight")
plt.close(fig1)
print(f"  Saved: {chart1_path}")

# Chart 2 — Overrun analysis heatmap
fig2 = insights.plot_overrun_heatmap(surgeries_df)
chart2_path = OUTPUT_DIR / "02_overrun_analysis.png"
fig2.savefig(chart2_path, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"  Saved: {chart2_path}")

# Chart 3 — Patient flow heatmap
fig3 = insights.plot_patient_flow_heatmap(patient_flow_df)
chart3_path = OUTPUT_DIR / "03_patient_flow.png"
fig3.savefig(chart3_path, dpi=150, bbox_inches="tight")
plt.close(fig3)
print(f"  Saved: {chart3_path}")


# ══════════════════════════════════════════════════════════════════════════
# Done
# ══════════════════════════════════════════════════════════════════════════
banner("Summary")
print(f"  Surgery volume MAE   — SARIMA:  {evaluator.mae(actual_test_ts, sarima_forecast):.2f} surgeries/day")
print(f"  Surgery volume MAE   — Prophet: {evaluator.mae(actual_test_ts, prophet_forecast):.2f} surgeries/day")
print(f"  Duration prediction MAE (XGB):  {evaluator.mae(y_test.values, xgb_preds):.1f} minutes")
print(f"  SARIMA 95% PI coverage:          {evaluator.coverage(actual_test_ts, sarima_lower, sarima_upper):.2%}")
print(f"  GradientBoosting 95% PI coverage:         {evaluator.coverage(y_test.values, xgb_lower, xgb_upper):.2%}")
print()
print("✅ Complete — charts saved to outputs/")
